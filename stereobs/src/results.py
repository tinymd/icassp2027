"""Collect diagnostics, finalize evaluation, and serialize history/result records.

Preserves archived JSON field names and the common-coverage evaluation protocol."""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .. import config, determinism, metrics
from ..dataset import BatchBuilder, coverage, splits
from ..dataset.candidates import CANDIDATE_INDEX_VERSION
from ..dataset.featurize import COMMON_COVERAGE_STORES
from ..model import ObservationModel
from .infer import evaluate
from .options import selection_start_epoch


@dataclass
class History:
    """Per-epoch metrics, retaining the field names used in archived result.json files."""

    epoch: List[int] = field(default_factory=list)
    loss: List[float] = field(default_factory=list)
    nll: List[float] = field(default_factory=list)
    mean_gamma: List[float] = field(default_factory=list)
    val_metric: List[float] = field(default_factory=list)
    test_metric: List[float] = field(default_factory=list)
    val_ap: List[float] = field(default_factory=list)
    test_ap: List[float] = field(default_factory=list)
    val_median_auc: List[float] = field(default_factory=list)
    test_median_auc: List[float] = field(default_factory=list)
    seconds: List[float] = field(default_factory=list)
    frac_decided: List[float] = field(default_factory=list)
    median_abs_delta: List[float] = field(default_factory=list)
    cand_spread: List[float] = field(default_factory=list)
    rho_sd: List[float] = field(default_factory=list)
    q_tau: List[float] = field(default_factory=list)
    q_max: List[float] = field(default_factory=list)
    q_max_bayes: List[float] = field(default_factory=list)
    w_delta: List[float] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)
    stereo_beta: List[float] = field(default_factory=list)

    def add(self, **kw) -> None:
        for k, v in kw.items():
            getattr(self, k).append(v)


@dataclass
class RunResult:
    """Selected model metrics and provenance, serialized in the paper's result format."""

    model: str
    domain: str
    best_epoch: int
    best_val: float
    history: History
    test: metrics.Evaluation
    val: metrics.Evaluation
    n_dropped: int
    seconds: float

    n_test_scored: int = 0

    dropped_rows: Tuple[int, ...] = ()

    n_test_common: int = 0

    test_common: Optional[metrics.Evaluation] = None
    split_counts: Dict[str, int] = field(default_factory=dict)

    split_version: int = 0

    selection_start: int = 0

    seed: int = config.SEED
    determinism: Dict[str, object] = field(default_factory=dict)
    train_config: Dict[str, object] = field(default_factory=dict)
    train_overrides: Dict[str, object] = field(default_factory=dict)
    model_config: Dict[str, object] = field(default_factory=dict)

    train_config_from_registry: bool = True

    corruption: Optional[Dict[str, object]] = None

    def save(self, run_dir: str) -> None:
        config.ensure_dirs(run_dir)
        payload = {
            "model": self.model, "domain": self.domain,
            "seed": self.seed,
            "determinism": self.determinism,
            "train_config": self.train_config,
            "train_overrides": self.train_overrides,
            "model_config": self.model_config,
            "train_config_from_registry": self.train_config_from_registry,
            "best_epoch": self.best_epoch, "best_val": self.best_val,
            "selection_start": self.selection_start,
            "n_dropped": self.n_dropped,
            "dropped_rows": list(self.dropped_rows),
            "seconds": self.seconds,
            "n_test_scored": self.n_test_scored,
            "candidate_index_version": CANDIDATE_INDEX_VERSION,
            "split": self.split_counts,
            "split_version": self.split_version,
            "history": self.history.__dict__,
            "test": self.test.flat(), "val": self.val.flat(),
        }
        if self.test_common is not None:
            payload["test_common"] = {
                **self.test_common.flat(), "n": self.n_test_common,
            }
        if self.corruption is not None:
            payload["corruption"] = dict(self.corruption)
        with open(os.path.join(run_dir, "result.json"), "w") as f:
            json.dump(payload, f, indent=2, default=float)
        with open(os.path.join(run_dir, "report.txt"), "w") as f:
            f.write(self.val.report() + "\n\n" + self.test.report() + "\n")


@torch.no_grad()
def batch_statistics(out, batch) -> Dict[str, float]:
    """Summarize candidate spread and attribution; keep legacy diagnostic field names."""
    nan = float("nan")

    amb = ~out.branches.is_anchor
    n = int(amb.sum())
    if n == 0:
        return {"frac_decided": nan, "median_abs_delta": nan,
                "cand_spread": nan, "rho_sd": nan,
                "q_max": nan, "q_max_bayes": nan}
    gamma_t = out.branches.gamma_t[amb]
    delta = out.branches.delta[amb]
    log_rho = out.branches.log_rho[amb]
    cl = out.cand_logits[amb]
    return {
        "frac_decided": float(((gamma_t - 0.5).abs() > 0.25).float().mean()),
        "median_abs_delta": float(delta.abs().median()),
        "cand_spread": _cand_spread(cl, batch, amb),
        "rho_sd": float(log_rho.std()) if n > 1 else nan,
        "q_max": float(out.branches.q_t[amb].max(dim=1).values.mean()),
        "q_max_bayes": float(out.branches.q[amb].max(dim=1).values.mean()),
    }


def _cand_spread(cl: torch.Tensor, batch, amb: torch.Tensor) -> float:
    m = batch.cand_mask[amb].unsqueeze(-1)
    big = torch.where(m, cl, torch.full_like(cl, -1e9))
    small = torch.where(m, cl, torch.full_like(cl, 1e9))
    spread = big.max(dim=1).values - small.min(dim=1).values

    take = batch.label_mask[amb] > 0
    return float(spread[take].median()) if take.any() else float("nan")


def mean_batch_statistics(stats: Sequence[Dict[str, float]]) -> Dict[str, float]:
    out = {}
    for k in ("frac_decided", "median_abs_delta", "cand_spread", "rho_sd",
              "q_max", "q_max_bayes"):
        vals = [s[k] for s in stats if s[k] == s[k]]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def _train_provenance(
    tc: config.TrainConfig, model_key: str, domain_key: str,
) -> Tuple[Dict[str, object], bool]:
    overrides = config.train_overrides_for(model_key, domain_key)
    return overrides, config.train_for(model_key, domain_key) == tc


def finish(
    model: ObservationModel,
    builder: BatchBuilder,
    split: splits.Split,
    device: torch.device,
    model_key: str,
    tc: config.TrainConfig,
    hist: History,
    best_epoch: int,
    best_val: float,
    t_start: float,
    seed: int,
) -> RunResult:
    """Evaluate the selected model and collect reproducibility metadata without saving."""
    want_post = model.has_posterior and builder.data.ambiguity == "marginal"
    ev_val, _ = evaluate(model, builder, split, "val", device, model_key, tc.batch_size)
    ev_test, p_test = evaluate(model, builder, split, "test", device, model_key,
                               tc.batch_size, with_posterior=want_post)

    shared_test = coverage.evaluable_rows(
        builder.data.domain, sorted(COMMON_COVERAGE_STORES), rows=split.test
    )
    ev_common, p_common = None, None
    if len(shared_test) < len(split.test):
        ev_common, p_common = evaluate(
            model, builder, split, "test", device, model_key, tc.batch_size,
            restrict_to=shared_test,
        )

    overrides, from_registry = _train_provenance(tc, model_key, builder.data.domain)
    return RunResult(
        model=model_key, domain=builder.data.domain,
        best_epoch=best_epoch, best_val=best_val, history=hist,
        test=ev_test, val=ev_val,
        n_dropped=builder.n_dropped_total, seconds=time.time() - t_start,
        n_test_scored=len(p_test.rows),
        dropped_rows=tuple(sorted(builder.dropped_rows)),
        n_test_common=len(p_common.rows) if p_common is not None else 0,
        test_common=ev_common,
        split_counts=split.counts(),
        split_version=config.split_version(builder.data.domain),
        selection_start=selection_start_epoch(tc),
        seed=seed, determinism=determinism.settings(),
        train_config=asdict(tc), train_overrides=overrides,
        model_config=config.model_settings(model_key),
        train_config_from_registry=from_registry,
        corruption=(None if builder.data.corruption is None
                    else builder.data.corruption.summary()),
    )

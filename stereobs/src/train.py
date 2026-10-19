"""Build paper recipes, dispatch Torch/RF/EM training, and save per-seed artifacts.

Owns initialization and checkpoint writes; optimization lives in the two loop modules."""

import os
from typing import Optional

import numpy as np
import torch

from .. import config, determinism
from ..dataset import BatchBuilder, DomainData, featurize, splits
from ..dataset.featurize import encoder_store
from ..encoders import SEEDED_ENCODERS, build_encoder
from ..model import ObservationModel
from .forest_loop import train_forest, train_forest_em
from .infer import Predictions, evaluate, predict_rows
from .options import (
    config_drop_masked, config_drop_rate, config_drop_selection,
    config_drop_summary, dropout_kwargs, selection_start_epoch,
)
from .results import History, RunResult
from .torch_loop import train_torch


def pick_device(spec: Optional[str] = None) -> torch.device:
    spec = spec or os.environ.get("STEREOBS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cuda":
        spec = "cuda:0"
    return torch.device(spec)


def run(
    model_key: str,
    domain_key: str,
    device: Optional[str] = None,
    tc: Optional[config.TrainConfig] = None,
    seed: int = config.SEED,
    warm_cache: bool = True,
    verbose: bool = True,
    save: bool = True,
) -> RunResult:
    """Execute one model/domain/seed recipe; save=False keeps run artifacts untouched."""
    mc = config.model(model_key)
    dc = config.domain(domain_key)
    tc = config.train_for(model_key, domain_key) if tc is None else tc
    dev = pick_device(device)
    determinism.enable()
    if verbose:
        s = determinism.settings()
        print(f"  determinism: cudnn deterministic={s['cudnn_deterministic']} "
              f"benchmark={s['cudnn_benchmark']} "
              f"cublas={s['cublas_workspace_config']} "
              f"warn_only={s['warn_only']} torch {s['torch']} cuda {s['cuda']}",
              flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))

    split = splits.get_split(domain_key)

    sel = config_drop_selection(tc, domain_key)
    data = DomainData(domain_key, ambiguity=mc.ambiguity, seed=seed, corruption=sel)
    encoder = build_encoder(
        mc.encoder, n_tasks=dc.n_tasks,
        **({"seed": seed} if mc.encoder in SEEDED_ENCODERS else {}),
        **{**mc.encoder_kwargs, **dropout_kwargs(tc, mc, model_key)},
    )
    store = featurize.get_store(encoder_store(mc.encoder))

    if warm_cache:
        all_rows = list(split.train) + list(split.val) + list(split.test)
        stats = BatchBuilder(data, encoder, store).warm(all_rows, label=f"{mc.encoder}/{domain_key}")
        if verbose:
            print(f"  cache: {stats}", flush=True)

    masked_rows = split.probe_masked
    if sel is not None and config_drop_masked(tc):
        masked_rows = sorted(set(masked_rows) | set(sel.rows))
    builder = BatchBuilder(
        data, encoder, store, masked_rows=masked_rows
    )

    model = ObservationModel(encoder, domain_key)

    if verbose:
        print(f"[{model_key} / {domain_key}] {split.counts()}  device={dev}", flush=True)
    if encoder.is_torch:
        res = train_torch(model, builder, split, dev, model_key, tc,
                          verbose=verbose, seed=seed)
    elif encoder.is_em:
        res = train_forest_em(model, builder, split, dev, model_key, tc,
                              verbose=verbose, seed=seed)
    else:
        res = train_forest(model, builder, split, dev, model_key, tc,
                           verbose=verbose, seed=seed)

    if verbose:
        print(res.test.report(), flush=True)
    if save:
        run_dir = dc.run_dir(model_key, seed)
        res.save(run_dir)
        if encoder.is_torch:
            torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))

        det_path = determinism.record(run_dir)
        if verbose:
            print(f"  saved -> {run_dir}", flush=True)
            if det_path:
                print(f"  ! {len(determinism.captured())} nondeterministic op(s) "
                      f"skipped -- see {det_path}", flush=True)
    return res

__all__ = [
    "History", "Predictions", "RunResult", "config_drop_masked", "config_drop_rate",
    "config_drop_selection", "config_drop_summary", "dropout_kwargs",
    "encoder_store", "evaluate", "pick_device", "predict_rows", "run",
    "selection_start_epoch", "train_forest", "train_forest_em", "train_torch",
]

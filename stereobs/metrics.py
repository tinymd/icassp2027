"""Compute task AUC/AP/Jaccard, stereoisomer ranking, posterior, and invariance metrics."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _valid_task(y: np.ndarray, m: np.ndarray) -> bool:
    yy = y[m.astype(bool)]
    return yy.size > 0 and 0 < yy.sum() < yy.size


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    yy = y[order]
    n_pos = float(yy.sum())
    n_neg = float(len(yy) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[yy == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="mergesort")
    yy = y[order].astype(np.float64)
    s = score[order]
    n_pos = yy.sum()
    if n_pos == 0:
        return float("nan")
    ap, tp, seen, prev_recall = 0.0, 0.0, 0, 0.0
    i = 0
    while i < len(yy):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        tp += yy[i : j + 1].sum()
        seen = j + 1
        recall = tp / n_pos
        ap += (recall - prev_recall) * (tp / seen)
        prev_recall = recall
        i = j + 1
    return float(ap)


@dataclass
class TaskMetrics:
    macro_auc: float
    macro_ap: float
    n_tasks_scored: int
    n_tasks_skipped: int

    median_auc: float = float("nan")
    per_task_auc: List[float] = field(default_factory=list)
    per_task_ap: List[float] = field(default_factory=list)

    jaccard: float = float("nan")
    n_undefined_jaccard: int = 0

    def summary(self) -> Dict[str, float]:
        return {
            "macro_auc": self.macro_auc,
            "median_auc": self.median_auc,
            "macro_ap": self.macro_ap,
            "n_tasks_scored": self.n_tasks_scored,
            "n_tasks_skipped": self.n_tasks_skipped,
            "jaccard": self.jaccard,
            "n_undefined_jaccard": self.n_undefined_jaccard,
        }


def macro_auc(
    logits: np.ndarray,
    y: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    if logits.ndim == 1:
        logits = logits[:, None]
    if y.ndim == 1:
        y = y[:, None]
    mask = np.ones_like(y, dtype=bool) if mask is None else mask.astype(bool)
    aucs = []
    for t in range(y.shape[1]):
        m = mask[:, t]
        if _valid_task(y[:, t], m):
            aucs.append(roc_auc(y[m, t], logits[m, t]))
    return float(np.mean(aucs)) if aucs else float("nan")


def task_metrics(
    logits: np.ndarray,
    y: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> TaskMetrics:
    if logits.ndim == 1:
        logits = logits[:, None]
    if y.ndim == 1:
        y = y[:, None]
    mask = np.ones_like(y, dtype=bool) if mask is None else mask.astype(bool)

    aucs, aps = [], []
    skipped = 0
    for t in range(y.shape[1]):
        m = mask[:, t]
        if not _valid_task(y[:, t], m):
            skipped += 1
            continue
        aucs.append(roc_auc(y[m, t], logits[m, t]))
        aps.append(average_precision(y[m, t], logits[m, t]))
    jaccard, n_undefined = jaccard_similarity(logits, y, mask)
    return TaskMetrics(
        macro_auc=float(np.mean(aucs)) if aucs else float("nan"),
        median_auc=float(np.median(aucs)) if aucs else float("nan"),
        macro_ap=float(np.mean(aps)) if aps else float("nan"),
        n_tasks_scored=len(aucs),
        n_tasks_skipped=skipped,
        per_task_auc=aucs,
        per_task_ap=aps,
        jaccard=jaccard,
        n_undefined_jaccard=n_undefined,
    )

PAIR_TIE_TOL = 1e-4

JACCARD_THRESHOLD = 0.5


def jaccard_similarity(
    logits: np.ndarray,
    y: np.ndarray,
    mask: Optional[np.ndarray] = None,
    threshold: float = JACCARD_THRESHOLD,
) -> Tuple[float, int]:
    logits = np.asarray(logits, dtype=float)
    y = np.asarray(y, dtype=float)
    if logits.ndim == 1:
        logits = logits[:, None]
    if y.ndim == 1:
        y = y[:, None]
    observed = (np.ones_like(y, dtype=bool) if mask is None
                else np.asarray(mask).astype(bool))

    pred = (_sigmoid(logits) >= threshold) & observed
    true = (y >= 0.5) & observed

    inter = (pred & true).sum(axis=1)
    union = (pred | true).sum(axis=1)
    defined = union > 0
    if not defined.any():
        return float("nan"), int(len(union))
    return float((inter[defined] / union[defined]).mean()), int((~defined).sum())


@dataclass
class PairMetrics:
    accuracy: float
    ci_low: float
    ci_high: float
    n_comparisons: int
    n_pairs: int
    tie_frac: float
    mean_abs_gap: float

    def summary(self) -> Dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_comparisons": self.n_comparisons,
            "n_pairs": self.n_pairs,
            "tie_frac": self.tie_frac,
            "mean_abs_gap": self.mean_abs_gap,
            "tie_tol": PAIR_TIE_TOL,
        }


def pair_discrimination(
    logits: np.ndarray,
    y: np.ndarray,
    groups: Dict[str, Sequence[int]],
    row_to_pos: Dict[int, int],
    mask: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> PairMetrics:
    if logits.ndim == 1:
        logits = logits[:, None]
    if y.ndim == 1:
        y = y[:, None]
    mask = np.ones_like(y, dtype=bool) if mask is None else mask.astype(bool)

    per_pair: List[List[float]] = []
    gaps: List[float] = []
    for rows in groups.values():
        pos = [row_to_pos[r] for r in rows if r in row_to_pos]
        if len(pos) < 2:
            continue
        for a_i in range(len(pos)):
            for b_i in range(a_i + 1, len(pos)):
                a, b = pos[a_i], pos[b_i]
                cells: List[float] = []
                for t in range(y.shape[1]):
                    if not (mask[a, t] and mask[b, t]) or y[a, t] == y[b, t]:
                        continue
                    hi, lo = (a, b) if y[a, t] == 1 else (b, a)
                    d = float(logits[hi, t] - logits[lo, t])
                    gaps.append(abs(d))

                    cells.append(
                        1.0 if d > PAIR_TIE_TOL
                        else (0.5 if d >= -PAIR_TIE_TOL else 0.0)
                    )
                if cells:
                    per_pair.append(cells)

    flat = [c for cells in per_pair for c in cells]
    if not flat:
        return PairMetrics(float("nan"), float("nan"), float("nan"), 0,
                           len(per_pair), float("nan"), float("nan"))

    acc = float(np.mean(flat))
    rng = np.random.RandomState(seed)
    boot = np.empty(n_boot)
    n_p = len(per_pair)
    for b in range(n_boot):
        pick = rng.randint(0, n_p, size=n_p)
        vals = [c for i in pick for c in per_pair[i]]
        boot[b] = np.mean(vals)
    return PairMetrics(
        accuracy=acc,
        ci_low=float(np.percentile(boot, 2.5)),
        ci_high=float(np.percentile(boot, 97.5)),
        n_comparisons=len(flat),
        n_pairs=n_p,
        tie_frac=float(np.mean([g <= PAIR_TIE_TOL for g in gaps])),
        mean_abs_gap=float(np.mean(gaps)),
    )


@dataclass
class PosteriorReport:
    n_ambiguous: int
    gamma_mean: float
    gamma_std: float
    gamma_frac_mixture: float
    gamma_frac_decided: float
    q_max_mean: float
    q_entropy_mean: float
    q_entropy_uniform: float
    kl_from_uniform: float

    def summary(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def posterior_report(
    gamma: np.ndarray,
    q: np.ndarray,
    cand_mask: np.ndarray,
    is_anchor: np.ndarray,
) -> PosteriorReport:
    amb = ~is_anchor.astype(bool)
    n = int(amb.sum())
    if n == 0:
        nan = float("nan")
        return PosteriorReport(0, nan, nan, nan, nan, nan, nan, nan, nan)

    g = gamma[amb]
    qq = q[amb]
    m = cand_mask[amb].astype(bool)
    n_cand = m.sum(axis=1).clip(min=1)

    safe = np.where(m, np.clip(qq, 1e-12, 1.0), 1.0)
    ent = -(np.where(m, safe * np.log(safe), 0.0)).sum(axis=1)
    ent_unif = np.log(n_cand.astype(np.float64))

    return PosteriorReport(
        n_ambiguous=n,
        gamma_mean=float(g.mean()),
        gamma_std=float(g.std()),
        gamma_frac_mixture=float((g > 0.5).mean()),
        gamma_frac_decided=float((np.abs(g - 0.5) > 0.25).mean()),
        q_max_mean=float(np.where(m, qq, -np.inf).max(axis=1).mean()),
        q_entropy_mean=float(ent.mean()),
        q_entropy_uniform=float(ent_unif.mean()),
        kl_from_uniform=float((ent_unif - ent).mean()),
    )


@dataclass
class InvarianceReport:
    n_molecules: int
    max_abs_delta: float
    mean_abs_delta: float
    frac_changed: float
    tol: float

    def summary(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def invariance_report(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    tol: float = 1e-4,
) -> InvarianceReport:
    d = np.abs(np.asarray(logits_a, dtype=np.float64) - np.asarray(logits_b, dtype=np.float64))
    if d.ndim == 1:
        d = d[:, None]
    return InvarianceReport(
        n_molecules=int(d.shape[0]),
        max_abs_delta=float(d.max()) if d.size else float("nan"),
        mean_abs_delta=float(d.mean()) if d.size else float("nan"),
        frac_changed=float((d.max(axis=1) > tol).mean()) if d.size else float("nan"),
        tol=tol,
    )


def stratified_task_metrics(
    logits: np.ndarray,
    y: np.ndarray,
    stereo_class: Sequence[str],
    mask: Optional[np.ndarray] = None,
) -> Dict[str, TaskMetrics]:
    cls = np.asarray(stereo_class)
    out = {"all": task_metrics(logits, y, mask)}
    for name in ("achiral", "specified"):
        sel = cls == name
        if sel.sum() == 0:
            continue
        out[name] = task_metrics(
            logits[sel], y[sel], None if mask is None else mask[sel]
        )
    return out


@dataclass
class Evaluation:
    model: str
    domain: str
    split: str
    task: Dict[str, TaskMetrics]
    pair: Optional[PairMetrics] = None
    posterior: Optional[PosteriorReport] = None
    invariance: Optional[InvarianceReport] = None

    def flat(self) -> Dict[str, float]:
        row: Dict[str, float] = {"model": self.model, "domain": self.domain,
                                 "split": self.split}
        for name, tm in self.task.items():
            prefix = "" if name == "all" else f"{name}_"
            for k, v in tm.summary().items():
                row[f"{prefix}{k}"] = v
        if self.pair is not None:
            row.update({f"pair_{k}": v for k, v in self.pair.summary().items()})
        if self.posterior is not None:
            row.update({f"post_{k}": v for k, v in self.posterior.summary().items()})
        if self.invariance is not None:
            row.update({f"inv_{k}": v for k, v in self.invariance.summary().items()})
        return row

    def report(self) -> str:
        lines = [f"{self.model} / {self.domain} / {self.split}"]
        for name, tm in self.task.items():
            und = (f" ({tm.n_undefined_jaccard} undefined)"
                   if tm.n_undefined_jaccard else "")
            lines.append(
                f"  task[{name:10s}] AUC {tm.macro_auc:.4f}  "
                f"med {tm.median_auc:.4f}  AP {tm.macro_ap:.4f}"
                f"  J {tm.jaccard:.4f}{und}"
                f"  ({tm.n_tasks_scored} scored, {tm.n_tasks_skipped} skipped)"
            )
        if self.pair is not None:
            p = self.pair
            lines.append(
                f"  pair        acc {p.accuracy:.4f} "
                f"[{p.ci_low:.4f}, {p.ci_high:.4f}]  ties {p.tie_frac:.3f}  "
                f"gap {p.mean_abs_gap:.4f}  (n={p.n_comparisons}, {p.n_pairs} pairs)"
            )
        if self.posterior is not None:
            q = self.posterior
            lines.append(
                f"  gamma       mean {q.gamma_mean:.4f} sd {q.gamma_std:.4f}  "
                f"mixture {q.gamma_frac_mixture:.3f}  decided {q.gamma_frac_decided:.3f}"
            )
            lines.append(
                f"  q(z|m)      max {q.q_max_mean:.4f}  H {q.q_entropy_mean:.4f} "
                f"vs uniform {q.q_entropy_uniform:.4f}  KL {q.kl_from_uniform:.4f}"
            )
        if self.invariance is not None:
            v = self.invariance
            lines.append(
                f"  invariance  max|d| {v.max_abs_delta:.3e}  "
                f"mean|d| {v.mean_abs_delta:.3e}  changed {v.frac_changed:.3f}"
            )
        return "\n".join(lines)

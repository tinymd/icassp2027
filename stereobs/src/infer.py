"""Predict marginal properties and evaluate fixed split rows and stereoisomer pairs.

Contains no optimizer or checkpoint writes; predict is an alias for predict_rows."""
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from .. import config, metrics
from ..dataset import BatchBuilder, scatter_candidates
from ..dataset import splits
from ..model import ObservationModel, marginal_logits


@dataclass
class Predictions:
    rows: np.ndarray
    logits: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    gamma: np.ndarray
    q: np.ndarray
    cand_mask: np.ndarray
    is_anchor: np.ndarray

    @property
    def row_to_pos(self) -> Dict[int, int]:
        return {int(r): i for i, r in enumerate(self.rows)}


def _pad_to(a: np.ndarray, width: int) -> np.ndarray:
    if a.shape[1] >= width:
        return a
    return np.pad(a, ((0, 0), (0, width - a.shape[1])))


@torch.no_grad()
def predict_rows(
    model: ObservationModel,
    builder: BatchBuilder,
    rows: Sequence[int],
    device: torch.device,
    batch_size: int = 64,
) -> Predictions:
    """Return label-independent predictions and separate label-conditioned attribution."""
    is_torch = model.encoder.is_torch
    if is_torch:
        model.eval()
    out_rows, out_logits, out_y, out_mask = [], [], [], []
    out_gamma, out_q, out_cmask, out_anchor = [], [], [], []
    for batch in builder.iter_batches(rows, batch_size):
        if is_torch:
            b = batch.to(device, encoder=model.encoder)
            fo = model(b)
            logits = fo.mol_logits.float().cpu().numpy()
            cmask = b.cand_mask.cpu().numpy()
            gamma = fo.branches.gamma.float().cpu().numpy()
            q = fo.branches.q.float().cpu().numpy()
            anchor = fo.branches.is_anchor.cpu().numpy()
            y, m = b.y.cpu().numpy(), b.label_mask.cpu().numpy()
        else:
            flat = np.asarray(model.encoder.forward(batch.cand_batch), dtype=np.float64)
            cl = scatter_candidates(
                torch.as_tensor(flat), batch.segment, batch.slot, batch.size, batch.zmax
            )
            logits = marginal_logits(cl, batch.cand_mask).numpy()
            gamma = np.full(batch.size, np.nan)
            q = batch.cand_mask.numpy().astype(np.float64)
            q = q / q.sum(axis=1, keepdims=True).clip(min=1.0)
            anchor = (batch.cand_mask.sum(dim=1) <= 1).numpy()
            cmask = batch.cand_mask.numpy()
            y, m = batch.y.numpy(), batch.label_mask.numpy()
        out_rows.append(batch.rows.cpu().numpy())
        out_logits.append(logits)
        out_y.append(y)
        out_mask.append(m)
        out_gamma.append(gamma)
        out_q.append(q)
        out_cmask.append(cmask)
        out_anchor.append(anchor)

    zmax = max(a.shape[1] for a in out_q)
    return Predictions(
        rows=np.concatenate(out_rows),
        logits=np.concatenate(out_logits),
        y=np.concatenate(out_y),
        mask=np.concatenate(out_mask).astype(bool),
        gamma=np.concatenate(out_gamma),
        q=np.concatenate([_pad_to(a, zmax) for a in out_q]),
        cand_mask=np.concatenate([_pad_to(a, zmax) for a in out_cmask]).astype(bool),
        is_anchor=np.concatenate(out_anchor).astype(bool),
    )


def evaluate(
    model: ObservationModel,
    builder: BatchBuilder,
    split: splits.Split,
    which: str,
    device: torch.device,
    model_key: str,
    batch_size: int = 64,
    with_posterior: bool = False,
    restrict_to: Optional[Sequence[int]] = None,
) -> Tuple[metrics.Evaluation, Predictions]:
    """Score task strata and held-out pairs; optionally summarize training attributions."""
    rows = {"train": split.train, "val": split.val, "test": split.test}[which]
    if restrict_to is not None:
        keep = set(int(r) for r in restrict_to)
        rows = [int(r) for r in rows if int(r) in keep]
    pred = predict_rows(model, builder, rows, device, batch_size)
    data = builder.data
    stereo = [data.stereo_class[int(r)] for r in pred.rows]

    task = metrics.stratified_task_metrics(pred.logits, pred.y, stereo, pred.mask)

    pair = None
    if which == "test" and split.diagnostic_groups:
        pair = metrics.pair_discrimination(
            pred.logits, pred.y, split.diagnostic_groups, pred.row_to_pos,
            mask=pred.mask, seed=config.SPLIT_SEED % (2 ** 31),
        )

    post = None
    if with_posterior:
        amb = [r for r in split.train_ambiguous]
        if amb:
            p_amb = predict_rows(model, builder, amb, device, batch_size)
            post = metrics.posterior_report(
                p_amb.gamma, p_amb.q, p_amb.cand_mask, p_amb.is_anchor
            )

    ev = metrics.Evaluation(
        model=model_key, domain=data.domain, split=which,
        task=task, pair=pair, posterior=post,
    )
    return ev, pred

predict = predict_rows

__all__ = ["Predictions", "predict", "predict_rows", "evaluate", "primary_metric"]


def primary_metric(ev: metrics.Evaluation) -> float:
    return ev.task["all"].macro_auc

"""Fit fingerprint controls and group-bootstrap SLA forests with EM attribution updates."""
import math
import time
from typing import Optional

import numpy as np
import torch

from .. import config
from ..dataset import BatchBuilder, splits
from ..model import ObservationModel
from .options import (
    em_class_weight,
    em_group_bootstrap, em_initial_weights, em_keep_frac, em_rel_patience,
    em_rel_tol, em_rounds, em_tau_schedule, sample_anchor_weight,
)
from .infer import evaluate, primary_metric
from .results import (
    History, RunResult, batch_statistics, finish, mean_batch_statistics,
)


def train_forest(
    model: ObservationModel,
    builder: BatchBuilder,
    split: splits.Split,
    device: torch.device,
    model_key: str,
    tc: config.TrainConfig = config.TRAIN,
    verbose: bool = True,
    seed: int = config.SEED,
) -> RunResult:
    t_start = time.time()
    if builder.data.corruption is not None:
        raise ValueError(
            f"{model_key} declares configuration dropout but is fit by a forest, "
            f"which featurizes `record(r).candidates[0]` -- the enumeration's "
            f"first candidate, i.e. an invented configuration. No stress cell is "
            f"a forest row, and one that were would not be measuring what its "
            f"name says."
        )
    rows = [r for r in split.train if r not in builder.masked_rows]
    data = builder.data
    X, y, m, kept = [], [], [], 0
    for r in rows:
        rec = data.record(r)
        f = builder.store.get(rec.candidates[0] if rec.candidates else rec.smiles)
        if f is None:
            continue
        X.append(np.asarray(f, dtype=np.float32))
        y.append(data.y[r])
        m.append(data.label_mask[r])
        kept += 1
    if not X:
        raise RuntimeError("no anchor rows featurized; cannot fit the forest")
    X = np.stack(X)
    y = np.stack(y)
    m = np.stack(m).astype(bool)
    if verbose:
        print(f"  fitting {model.encoder.n_tasks} forests on {kept} train rows"
              f" ({X.shape[1]} bits)", flush=True)
    model.encoder.fit(X, y, m)

    hist = History()
    ev_val, _ = evaluate(model, builder, split, "val", device, model_key, tc.batch_size)
    v = primary_metric(ev_val)
    hist.add(epoch=0, loss=float("nan"), nll=float("nan"), mean_gamma=float("nan"),
             val_metric=v, seconds=time.time() - t_start)
    if verbose:
        print(f"  val {v:.4f}", flush=True)
    return finish(model, builder, split, device, model_key, tc, hist, 0, v, t_start,
                   seed)


def train_forest_em(
    model: ObservationModel,
    builder: BatchBuilder,
    split: splits.Split,
    device: torch.device,
    model_key: str,
    tc: config.TrainConfig = config.TRAIN,
    verbose: bool = True,
    seed: int = config.SEED,
) -> RunResult:
    t_start = time.time()
    n_rounds = em_rounds(tc)
    if builder.data.corruption is not None:
        raise ValueError(
            f"{model_key} declares configuration dropout but is fit by a forest, "
            f"which featurizes `record(r).candidates[0]` -- the enumeration's "
            f"first candidate, i.e. an invented configuration. No stress cell is "
            f"a forest row, and one that were would not be measuring what its "
            f"name says."
        )
    rows = [r for r in split.train if r not in builder.masked_rows]
    batches = list(builder.iter_batches(rows, tc.batch_size, shuffle=False))
    if not batches:
        raise RuntimeError("no training rows featurized; cannot run EM")

    X = np.concatenate([np.asarray(b.cand_batch, dtype=np.float32) for b in batches])
    y_fit = np.concatenate([b.y[b.segment].numpy() for b in batches])
    m_fit = np.concatenate([b.label_mask[b.segment].numpy() for b in batches]).astype(bool)

    gb = em_group_bootstrap(tc)
    keep_frac = em_keep_frac(tc)

    if gb and keep_frac is None:
        raise ValueError(
            "`extra['em_group_bootstrap']` is on but `extra['em_keep_frac']` is "
            "missing: how much of the sample each tree keeps *is* the resample "
            "this row is about, and neither value it could be defaulted to is "
            "innocent -- 1.0 is the `bootstrap=False` fit the row exists to be "
            "compared against. Set the fraction on the row."
        )
    if keep_frac is not None and not gb:
        raise ValueError(
            f"`extra['em_keep_frac']` is {keep_frac} but the draw is the stock "
            f"per-row one (`em_group_bootstrap` is not on), so nothing reads the "
            f"fraction: it would size a resample that never happens."
        )
    groups = (np.concatenate([b.rows[b.segment].numpy() for b in batches])
              if gb else None)

    anchor_w = sample_anchor_weight(tc)
    anchor_mul = None
    if anchor_w != 1.0:
        anchor_mul = np.where(
            np.concatenate([(~b.is_ambiguous)[b.segment].numpy() for b in batches]),
            anchor_w, 1.0)

    class_weight_unit = em_class_weight(tc)
    n_rows = len(X)
    if verbose:
        print(f"  EM: {n_rows} candidate rows from {sum(b.size for b in batches)} "
              f"molecules, {n_rounds} round(s), {X.shape[1]} bits", flush=True)
    hist = History()
    last_v = float("nan")

    w_prev: Optional[np.ndarray] = None

    rel_tol = em_rel_tol(tc)
    rel_k = em_rel_patience(tc)
    prev_loss = float("nan")
    rel_run = 0
    n_rounds_done = n_rounds
    for rnd in range(n_rounds):
        t_round = time.time()
        tau = em_tau_schedule(tc, rnd, n_rounds)

        e_step = tau != math.inf
        stats, nlls, losses, gammas = [], [], [], []
        if e_step:
            w_parts = []
            with torch.no_grad():
                for b in batches:
                    scale = 1.0 / b.label_mask.sum(dim=1).clamp(min=1.0)
                    out = model(b, q_tau=tau, ll_scale=scale)
                    br = out.branches
                    w_parts.append(br.q_t[b.segment, b.slot])
                    nlls.append(float(-br.log_p.mean()))
                    losses.append(float(-br.log_p_epi.mean()))
                    amb = ~br.is_anchor
                    gammas.append(float(br.gamma[amb].mean()) if bool(amb.any())
                                  else float("nan"))
                    stats.append(batch_statistics(out, b))
        else:
            w_parts = [em_initial_weights(b) for b in batches]
        w = torch.cat(w_parts).numpy().astype(np.float64)

        w_delta = (float(np.abs(w - w_prev).max()) if w_prev is not None
                   else float("nan"))
        w_prev = w

        this_loss = float(np.mean(losses)) if losses else float("nan")
        rel_gain = ((prev_loss - this_loss) / prev_loss
                    if prev_loss == prev_loss and this_loss == this_loss
                    else float("nan"))
        prev_loss = this_loss

        rel_run = (rel_run + 1 if rel_gain == rel_gain and rel_gain < rel_tol
                   else 0) if (tau == 1.0 and rel_tol is not None) else 0

        model.encoder.fit(X, y_fit, m_fit,
                          sample_weight=w if anchor_mul is None else w * anchor_mul,
                          groups=groups, keep_frac=keep_frac,
                          class_weight_unit=class_weight_unit)

        ev_val, _ = evaluate(model, builder, split, "val", device, model_key,
                             tc.batch_size)
        last_v = primary_metric(ev_val)

        ev_test, _ = evaluate(model, builder, split, "test", device, model_key,
                              tc.batch_size)
        red = mean_batch_statistics(stats)
        seen = [g for g in gammas if g == g]
        hist.add(
            epoch=rnd,
            loss=this_loss,
            nll=float(np.mean(nlls)) if nlls else float("nan"),
            mean_gamma=float(np.mean(seen)) if seen else float("nan"),
            val_metric=last_v, val_ap=ev_val.task["all"].macro_ap,
            val_median_auc=ev_val.task["all"].median_auc,
            test_metric=primary_metric(ev_test),
            test_ap=ev_test.task["all"].macro_ap,
            test_median_auc=ev_test.task["all"].median_auc,
            seconds=time.time() - t_round, q_tau=tau,
            q_max=red["q_max"], q_max_bayes=red["q_max_bayes"],
            cand_spread=red["cand_spread"], w_delta=w_delta,
        )
        if verbose:
            n_const = sum(not hasattr(t, "predict_proba") for t in model.encoder.models)

            trace = (f"em {hist.loss[-1]:.4f}  nll {hist.nll[-1]:.4f}  "
                     f"qmax {red['q_max']:.3f}  " if e_step else
                     f"init 1/|Z| (mean |Z| {n_rows / sum(b.size for b in batches):.2f})  ")

            dw = "-" if w_delta != w_delta else f"{w_delta:.2e}"

            dg = "-" if rel_gain != rel_gain else f"{rel_gain:.2e}"
            print(f"  round {rnd + 1:3d}/{n_rounds}  tau {tau:>6.3g}  dw {dw:>8}  "
                  f"d {dg:>9}  "
                  + trace +
                  f"val {last_v:.4f}  test {hist.test_metric[-1]:.4f}  "
                  f"{hist.seconds[-1]:.1f}s"
                  + (f"  [{n_const} constant task(s)]" if n_const else ""),
                  flush=True)

        if rel_tol is not None and rel_run >= rel_k:
            n_rounds_done = rnd + 1
            if verbose:
                print(f"  stop: relative gain {rel_gain:.2e} < em_rel_tol "
                      f"{rel_tol:.2e} for {rel_run} consecutive settled round(s), "
                      f"at round {rnd + 1}/{n_rounds}; this round is the model",
                      flush=True)
            break

    return finish(model, builder, split, device, model_key, tc, hist,
                   n_rounds_done - 1, last_v, t_start, seed)

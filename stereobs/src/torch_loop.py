"""Optimize graph encoders with attribution/stereo schedules and validation-selected checkpoints."""
import time

import numpy as np
import torch

from .. import config
from ..dataset import BatchBuilder, splits
from ..model import ObservationModel
from ..model.observation import q_tau_schedule, q_tau_settle_epoch
from .options import (
    check_stereo_beta_settles,
    cosine_lr, q_tau_anneal_from_first_on, q_tau_start_epoch,
    selection_start_epoch, stereo_beta_schedule, stereo_beta_settle_epoch,
)
from .infer import evaluate, primary_metric
from .results import (
    History, RunResult, batch_statistics, finish, mean_batch_statistics,
)

_EPOCH_STRIDE = 1_000_003


def train_torch(
    model: ObservationModel,
    builder: BatchBuilder,
    split: splits.Split,
    device: torch.device,
    model_key: str,
    tc: config.TrainConfig = config.TRAIN,
    log_every: int = 1,
    verbose: bool = True,
    seed: int = config.SEED,
) -> RunResult:
    model.to(device)

    if verbose and tc.extra.get("posterior_start_epoch"):
        off = int(tc.extra["posterior_start_epoch"])
        first_on = off + 1
        if q_tau_anneal_from_first_on(tc):
            note = (f"anneal from epoch {first_on} over the remaining "
                    f"{tc.epochs - first_on}")
        else:
            note = (f"anneal origin is epoch {off}, the last off epoch, so "
                    f"{tc.posterior_tau_start:g} is declared but never applied; "
                    f"the first temperature used is at epoch {first_on}")
        print(f"  posterior off: q_t = 1/|Z| for epochs 0..{off}, "
              f"{tc.posterior_tau_start:g} -> 1.0 -> {tc.posterior_tau_end:g}, "
              f"{note}", flush=True)
    if verbose and builder.data.corruption is not None:
        s = builder.data.corruption.summary()
        n = len(builder.data.corruption.rows)
        print(f"  config missing: {n} of {s['n_pool']} `specified` training rows "
              f"(x={s['rate']:.2f}); the pool as a whole has "
              f"{s['n_subsampled']} subsampled Z(flat) and {s['n_true_missing']} "
              f"whose recorded configuration is not among the candidates they "
              f"are fed", flush=True)
    if verbose:
        q_start = q_tau_start_epoch(tc)
        q_note = (
            f", q_tau settles at {q_tau_settle_epoch(tc.epochs, tc.posterior_tau_end_frac, q_start, q_tau_anneal_from_first_on(tc))}"
            if tc.posterior_tau else ""
        )
        lr_note = f", lr {tc.lr:g} -> {tc.lr_end:g}" if tc.lr_anneal else ""
        print(f"  selectable from epoch {selection_start_epoch(tc)} of {tc.epochs}{q_note}{lr_note}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    hist = History()

    first_selectable = selection_start_epoch(tc)
    best_val, best_epoch, best_state = -float("inf"), first_selectable - 1, None
    t_start = time.time()

    beta_warm = int(getattr(model.encoder, "stereo_beta_warm_epochs", 0))
    beta_ramp = int(getattr(model.encoder, "stereo_beta_ramp_epochs", 0))
    if beta_ramp > 0:
        if not hasattr(model.encoder, "set_stereo_beta"):
            raise ValueError(
                f"{model_key} declares a stereo-channel gain schedule but "
                f"{type(model.encoder).__name__} cannot receive it"
            )
        check_stereo_beta_settles(beta_warm, beta_ramp, first_selectable)
        if verbose:
            print(f"  stereo gain: {beta_warm} epoch(s) at exactly 0.0, then "
                  f"0.0 -> 1.0 over {beta_ramp}, settled from epoch "
                  f"{stereo_beta_settle_epoch(beta_warm, beta_ramp)}",
                  flush=True)

    for epoch in range(tc.epochs):
        t0 = time.time()
        model.train()

        q_tau_t = (
            q_tau_schedule(epoch, tc.epochs, tc.posterior_tau_start,
                           tc.posterior_tau_end, tc.posterior_tau_ramp_frac,
                           tc.posterior_tau_dwell_frac, tc.posterior_tau_end_frac,
                           q_tau_start_epoch(tc), q_tau_anneal_from_first_on(tc))
            if tc.posterior_tau else None
        )

        lr_t = (
            cosine_lr(epoch, tc.epochs, tc.lr, tc.lr_end) if tc.lr_anneal else tc.lr
        )
        for group in opt.param_groups:
            group["lr"] = lr_t

        beta_t = stereo_beta_schedule(epoch, beta_warm, beta_ramp)
        if hasattr(model.encoder, "set_stereo_beta"):
            model.encoder.set_stereo_beta(beta_t)

        rows = split.train
        tot, tot_nll, n_batch, gammas, stats = 0.0, 0.0, 0, [], []
        for batch in builder.iter_batches(
            rows, tc.batch_size, shuffle=True, seed=seed + epoch * _EPOCH_STRIDE
        ):
            b = batch.to(device, encoder=model.encoder)
            out = model(b, q_tau=q_tau_t)

            terms = model.loss(out, anchor_weight=tc.anchor_weight)
            opt.zero_grad(set_to_none=True)
            terms.total.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            tot += float(terms.total)
            tot_nll += float(terms.nll)
            n_batch += 1
            if not torch.isnan(terms.mean_gamma):
                gammas.append(float(terms.mean_gamma))
            stats.append(batch_statistics(out, b))

        ev_val, _ = evaluate(model, builder, split, "val", device, model_key, tc.batch_size)
        v = primary_metric(ev_val)
        v_ap = ev_val.task["all"].macro_ap
        v_med = ev_val.task["all"].median_auc

        ev_test, _ = evaluate(model, builder, split, "test", device, model_key, tc.batch_size)
        v_test = primary_metric(ev_test)
        v_test_ap = ev_test.task["all"].macro_ap
        v_test_med = ev_test.task["all"].median_auc
        hist.add(
            epoch=epoch, loss=tot / max(n_batch, 1), nll=tot_nll / max(n_batch, 1),
            mean_gamma=float(np.mean(gammas)) if gammas else float("nan"),
            val_metric=v, test_metric=v_test, val_ap=v_ap, test_ap=v_test_ap,
            val_median_auc=v_med, test_median_auc=v_test_med,
            seconds=time.time() - t0, q_tau=q_tau_t if q_tau_t is not None else 1.0,
            lr=lr_t,
            stereo_beta=beta_t,
            **mean_batch_statistics(stats),
        )
        selecting = epoch >= first_selectable
        if selecting and v > best_val:
            best_val, best_epoch = v, epoch
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if verbose and (epoch % log_every == 0 or epoch == tc.epochs - 1):
            q_note = (
                f"  qtau {q_tau_t:6.3f}  qmax {hist.q_max[-1]:.3f}/{hist.q_max_bayes[-1]:.3f}"
                if tc.posterior_tau else ""
            )
            star = "  *" if epoch == best_epoch else ""
            print(
                f"  epoch {epoch:3d}  loss {hist.loss[-1]:.4f}  nll {hist.nll[-1]:.4f}"
                f"  val {v:.4f}  ap {v_ap:.4f}{q_note}"
                f"  lr {lr_t:.2e}{star}  ({hist.seconds[-1]:.1f}s)",
                flush=True,
            )
        if selecting and epoch - best_epoch >= tc.patience:
            if verbose:
                print(f"  early stop at {epoch} (best {best_epoch}, val {best_val:.4f})")
            break

    if verbose and first_selectable > 0 and best_epoch == first_selectable:
        print(f"  NOTE: the selected checkpoint is the first selectable epoch "
              f"({best_epoch}): no later epoch improved validation, so whatever "
              f"the run was waiting for -- a warm-up, a schedule settling, or "
              f"the flat floor -- was already paid for by the epoch it closed "
              f"on, and that is the result",
              flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return finish(model, builder, split, device, model_key, tc, hist,
                   best_epoch, best_val, t_start, seed)

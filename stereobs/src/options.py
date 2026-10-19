"""Validate configuration-drop/EM options and compute training and selection schedules."""
import math
from typing import Any, Dict, Optional, TYPE_CHECKING

import torch

from .. import config
from ..dataset import Batch
from ..encoders import DROPOUT_ENCODERS
from ..model.observation import q_tau_schedule, q_tau_settle_epoch

if TYPE_CHECKING:
    from ..dataset import corruption


def q_tau_start_epoch(tc: config.TrainConfig) -> int:
    return int(tc.extra.get("posterior_start_epoch", 0))

Q_TAU_ORIGIN_FIRST_ON = "first-on-epoch"


def q_tau_anneal_from_first_on(tc: config.TrainConfig) -> bool:
    v = tc.extra.get("q_tau_origin")
    if v is None:
        return False
    if v != Q_TAU_ORIGIN_FIRST_ON:
        raise ValueError(f"unsupported q_tau_origin: {v!r}; expected {Q_TAU_ORIGIN_FIRST_ON!r}")
    return True


def config_drop_rate(tc: config.TrainConfig) -> Optional[float]:
    value = tc.extra.get("config_drop")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("`extra['config_drop']` must be a retained numeric rate")
    rate = float(value)
    if rate not in config.CONFIG_DROP_RATES:
        raise ValueError(
            f"`extra['config_drop']` is {rate:g}; retained rates are "
            f"{config.CONFIG_DROP_RATES}"
        )
    return rate


def config_drop_selection(
    tc: config.TrainConfig, domain: str
) -> Optional["corruption.Corruption"]:
    from ..dataset import corruption

    rate = config_drop_rate(tc)
    if rate is None:
        return None
    declared = tc.extra.get("config_drop_version")
    if declared != config.CORRUPTION_VERSION:
        raise ValueError(f"config_drop_version={declared!r}; expected {config.CORRUPTION_VERSION}. "
            f"Rebuild: python -m stereobs.dataset.corruption --dataset {domain}")
    return corruption.selection(rate, domain)


def config_drop_summary(
    tc: config.TrainConfig, domain: str
) -> Optional[Dict[str, Any]]:
    sel = config_drop_selection(tc, domain)
    return None if sel is None else sel.summary()


def config_drop_masked(tc: config.TrainConfig) -> bool:
    return bool(tc.extra.get("config_drop_masked", False))


def em_rounds(tc: config.TrainConfig) -> int:
    if "em_rounds" not in tc.extra:
        raise ValueError("RF-EM requires extra['em_rounds'] in its training recipe")
    n = int(tc.extra["em_rounds"])
    if n <= 0:
        raise ValueError(f"em_rounds must be positive, got {n}")
    return n


def em_rel_tol(tc: config.TrainConfig) -> Optional[float]:
    if "em_rel_tol" not in tc.extra:
        return None
    tol = float(tc.extra["em_rel_tol"])
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"em_rel_tol must be finite and positive, got {tol!r}")
    return tol


def em_rel_patience(tc: config.TrainConfig) -> int:
    if "em_rel_patience" not in tc.extra:
        return 2
    k = int(tc.extra["em_rel_patience"])
    if k < 1:
        raise ValueError(f"em_rel_patience must be at least 1, got {k}")
    return k


def em_group_bootstrap(tc: config.TrainConfig) -> bool:
    if "em_group_bootstrap" not in tc.extra:
        return False
    v = tc.extra["em_group_bootstrap"]
    if not isinstance(v, bool):
        raise ValueError(f"em_group_bootstrap must be a bool, got {v!r}")
    return v


def em_keep_frac(tc: config.TrainConfig) -> Optional[float]:
    if "em_keep_frac" not in tc.extra:
        return None
    v = tc.extra["em_keep_frac"]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"em_keep_frac must be a numeric fraction, got {v!r}")
    if not math.isfinite(v) or not 0.0 < v <= 1.0:
        raise ValueError(f"em_keep_frac must be finite and in (0, 1], got {v!r}")
    return float(v)


def em_class_weight(tc: config.TrainConfig) -> str:
    v = tc.extra.get("em_class_weight", "row")
    if v not in ("row", "molecule"):
        raise ValueError(f"em_class_weight must be row or molecule, got {v!r}")
    return v


def sample_anchor_weight(tc: config.TrainConfig) -> float:
    if "sample_anchor_weight" not in tc.extra:
        return 1.0
    v = tc.extra["sample_anchor_weight"]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"sample_anchor_weight must be numeric, got {v!r}")
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"sample_anchor_weight must be finite and positive, got {v!r}")
    return float(v)


def em_tau_schedule(tc: config.TrainConfig, rnd: int, n_rounds: int) -> float:
    if rnd <= 0:
        return math.inf
    return q_tau_schedule(
        rnd - 1, n_rounds - 1,
        tc.posterior_tau_start, tc.posterior_tau_end,
        tc.posterior_tau_ramp_frac, tc.posterior_tau_dwell_frac,
        tc.posterior_tau_end_frac,
        start_epoch=q_tau_start_epoch(tc),
        anneal_from_first_on=q_tau_anneal_from_first_on(tc),
    )


def em_initial_weights(batch: Batch) -> torch.Tensor:
    m = batch.cand_mask.to(torch.float32)
    n_cand = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (m / n_cand)[batch.segment, batch.slot]


def selection_start_epoch(tc: config.TrainConfig) -> int:
    start = tc.selection_start
    if tc.posterior_tau:
        start = max(start, q_tau_settle_epoch(
            tc.epochs, tc.posterior_tau_end_frac,
            q_tau_start_epoch(tc), q_tau_anneal_from_first_on(tc),
        ))
    if start >= tc.epochs:
        raise ValueError("no selectable epoch; increase epochs or lower selection_start")
    return start


def dropout_kwargs(tc: config.TrainConfig, mc: config.ModelConfig,
                   model_key: str) -> Dict[str, object]:
    if tc.dropout is None:
        return {}
    if mc.encoder not in DROPOUT_ENCODERS:
        raise ValueError(f"{model_key}: encoder {mc.encoder!r} does not accept dropout={tc.dropout}")
    return {"dropout": tc.dropout}


def cosine_lr(epoch: int, n_epochs: int, lr_start: float, lr_end: float) -> float:
    if n_epochs <= 1:
        return lr_start
    t = epoch / (n_epochs - 1)
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * t))


def stereo_beta_schedule(
    epoch: int,
    warm_epochs: int = 0,
    ramp_epochs: int = 0,
    beta_start: float = 0.0,
    beta_end: float = 1.0,
) -> float:
    if ramp_epochs <= 0:
        return beta_end
    if epoch < warm_epochs:
        return beta_start
    t = (epoch - warm_epochs + 1) / ramp_epochs
    if t >= 1.0:
        return beta_end
    return beta_start + (beta_end - beta_start) * t


def stereo_beta_settle_epoch(warm_epochs: int, ramp_epochs: int) -> int:
    return warm_epochs + ramp_epochs - 1 if ramp_epochs > 0 else 0


def check_stereo_beta_settles(
    warm_epochs: int, ramp_epochs: int, first_selectable: int,
) -> None:
    if ramp_epochs <= 0:
        return
    settle = stereo_beta_settle_epoch(warm_epochs, ramp_epochs)
    if settle >= first_selectable:
        raise ValueError(f"stereo gain settles at epoch {settle}, but selection starts at {first_selectable}")

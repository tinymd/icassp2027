"""Compute epistemic SLA likelihood, stopped-gradient attribution, and temperature schedules."""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def _bernoulli_loglik(logits: Tensor, y: Tensor, mask: Tensor) -> Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none")
    return -(loss * mask).sum(dim=-1)


def posterior_predictive_logits(
    cand_logits: Tensor, q_t: Tensor, cand_mask: Tensor
) -> Tensor:
    eps = 1e-7 if cand_logits.dtype == torch.float32 else 1e-15
    weights = torch.where(cand_mask, q_t, torch.zeros_like(q_t)).unsqueeze(-1)
    probability = (weights * torch.sigmoid(cand_logits)).sum(dim=1)
    probability = probability.clamp(min=eps, max=1.0 - eps)
    return probability.log() - torch.log1p(-probability)


@dataclass
class BranchOutputs:
    log_p: Tensor
    q: Tensor
    q_t: Tensor
    is_anchor: Tensor
    gamma: Tensor
    delta: Tensor
    log_rho: Tensor
    gamma_t: Tensor
    log_p_mix: Tensor
    log_p_epi: Tensor
    log_p_t: Tensor


def observation_loglik(
    cand_logits: Tensor,
    cand_mask: Tensor,
    y: Tensor,
    label_mask: Tensor,
    q_temperature: Optional[float] = None,
    ll_scale: Optional[Tensor] = None,
) -> BranchOutputs:
    mask = cand_mask.to(cand_logits.dtype)
    n_candidates = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    log_prior = torch.log(mask / n_candidates + 1e-45).masked_fill(
        ~cand_mask, -float("inf")
    )
    log_likelihood = _bernoulli_loglik(
        cand_logits, y.unsqueeze(1), label_mask.unsqueeze(1)
    ).masked_fill(~cand_mask, -float("inf"))
    score = log_prior + log_likelihood
    log_p = torch.logsumexp(score, dim=1)
    q = torch.softmax(score.masked_fill(~cand_mask, -1e30), dim=1)

    if ll_scale is not None and q_temperature != float("inf"):
        temperature = 1.0 if q_temperature is None else q_temperature
        scaled = (log_prior + log_likelihood * ll_scale.unsqueeze(1)).masked_fill(
            ~cand_mask, -1e30
        )
        q_t = torch.softmax(scaled / temperature, dim=1).detach()
    elif q_temperature == float("inf"):
        q_t = (mask / n_candidates).detach()
    elif q_temperature is None or q_temperature == 1.0:
        q_t = q
    else:
        q_t = torch.softmax(score.masked_fill(~cand_mask, -1e30) / q_temperature, dim=1).detach()

    if q_t is not q:
        safe_score = torch.where(cand_mask, score, torch.zeros_like(score))
        log_p = log_p.detach() + (q_t * (safe_score - safe_score.detach())).sum(dim=1)

    nan = torch.full_like(log_p, float("nan"))
    is_anchor = cand_mask.sum(dim=1) <= 1
    return BranchOutputs(
        log_p=log_p, q=q, q_t=q_t, is_anchor=is_anchor,
        gamma=nan, delta=nan, log_rho=nan, gamma_t=nan,
        log_p_mix=log_p, log_p_epi=log_p, log_p_t=log_p,
    )


@dataclass
class LossTerms:
    total: Tensor
    nll: Tensor
    mean_gamma: Tensor
    frac_anchor: Tensor


def observation_loss(
    out: BranchOutputs,
    anchor_weight: float = 1.0,
    sample_weight: Optional[Tensor] = None,
) -> LossTerms:
    weights = torch.where(
        out.is_anchor, torch.full_like(out.log_p, anchor_weight),
        torch.ones_like(out.log_p),
    )
    if sample_weight is not None:
        weights = weights * sample_weight
    nll = -(weights * out.log_p).sum() / weights.sum().clamp(min=1.0)
    return LossTerms(
        total=nll, nll=nll.detach(),
        mean_gamma=torch.full((), float("nan"), device=nll.device),
        frac_anchor=out.is_anchor.float().mean().detach(),
    )


def q_tau_offset(start_epoch: int = 0) -> int:
    return int(start_epoch)


def q_tau_schedule(
    epoch: int,
    n_epochs: int,
    tau_start: float,
    tau_end: float,
    ramp_frac: float = 0.2,
    dwell_frac: float = 0.4,
    end_frac: float = 0.6,
    start_epoch: int = 0,
    anneal_from_first_on: bool = False,
) -> float:
    offset = q_tau_offset(start_epoch)
    origin = offset + int(start_epoch > 0 and anneal_from_first_on)
    span = n_epochs - origin
    ramp, dwell, end = (
        origin + ramp_frac * span,
        origin + dwell_frac * span,
        origin + end_frac * span,
    )
    if not origin <= ramp <= dwell <= end:
        raise ValueError("posterior-temperature phases must be ordered")
    if epoch <= offset:
        return math.inf if start_epoch else tau_start
    if epoch < ramp:
        return float(tau_start ** (1.0 - (epoch - origin) / (ramp - origin)))
    if epoch < dwell:
        return 1.0
    if epoch < end:
        return float(tau_end ** ((epoch - dwell) / (end - dwell)))
    return tau_end


def q_tau_settle_epoch(
    n_epochs: int,
    end_frac: float = 0.6,
    start_epoch: int = 0,
    anneal_from_first_on: bool = False,
) -> int:
    origin = start_epoch + int(start_epoch > 0 and anneal_from_first_on)
    return int(math.ceil(origin + end_frac * (n_epochs - origin)))

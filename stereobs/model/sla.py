"""Wrap a shared encoder to scatter candidate logits and compute SLA loss/predictions."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from ..dataset import Batch, scatter_candidates
from .observation import (
    BranchOutputs, LossTerms, observation_loglik, observation_loss,
    posterior_predictive_logits,
)


@dataclass
class ForwardOutputs:
    branches: BranchOutputs
    cand_logits: Tensor
    mol_logits: Tensor


class ObservationModel(nn.Module):
    """Apply epistemic SLA to candidate logits from any retained encoder adapter."""

    has_posterior = True

    def __init__(self, encoder, domain: str):
        super().__init__()
        self.encoder = encoder
        self.domain = domain
        if encoder.is_torch:
            self.enc_module = encoder.module

    def forward(
        self,
        batch: Batch,
        q_tau: Optional[float] = None,
        ll_scale: Optional[Tensor] = None,
    ) -> ForwardOutputs:
        flat = self.encoder.forward(batch.cand_batch)
        if not isinstance(flat, torch.Tensor):
            flat = torch.as_tensor(np.asarray(flat, dtype=np.float32))
        cand_logits = scatter_candidates(
            flat, batch.segment, batch.slot, batch.size, batch.zmax
        )
        branches = observation_loglik(
            cand_logits, batch.cand_mask, batch.y, batch.label_mask,
            q_temperature=q_tau, ll_scale=ll_scale,
        )
        return ForwardOutputs(
            branches=branches,
            cand_logits=cand_logits,
            mol_logits=marginal_logits(cand_logits, batch.cand_mask),
        )

    def loss(
        self,
        out: ForwardOutputs,
        anchor_weight: float = 1.0,
        sample_weight: Optional[Tensor] = None,
    ) -> LossTerms:
        return observation_loss(
            out.branches, anchor_weight=anchor_weight,
            sample_weight=sample_weight,
        )


def marginal_logits(cand_logits: Tensor, cand_mask: Tensor) -> Tensor:
    """Predict from uniformly weighted candidate probabilities, without using labels."""
    weights = cand_mask.to(cand_logits.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
    return posterior_predictive_logits(cand_logits, weights, cand_mask)

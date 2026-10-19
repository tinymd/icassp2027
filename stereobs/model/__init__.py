"""Expose the encoder wrapper and epistemic SLA likelihood and prediction functions."""

from .sla import ForwardOutputs, ObservationModel, marginal_logits
from .observation import (
    BranchOutputs, LossTerms, observation_loglik, observation_loss,
    posterior_predictive_logits,
)

__all__ = [
    "ForwardOutputs", "ObservationModel", "marginal_logits",
    "BranchOutputs", "LossTerms", "observation_loglik", "observation_loss",
    "posterior_predictive_logits",
]

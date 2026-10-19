"""Construct backbone adapters and declare their seed/dropout capabilities."""

from .base import BatchLike, Encoder, TorchEncoder
from .fingerprint import MorganRFEncoder, MorganRFEMEncoder
from .chienn import ChiENNEncoder

__all__ = [
    "BatchLike",
    "Encoder",
    "TorchEncoder",
    "MorganRFEncoder",
    "MorganRFEMEncoder",
    "ChiENNEncoder",
    "build_encoder",
    "SEEDED_ENCODERS",
    "DROPOUT_ENCODERS",
]


SEEDED_ENCODERS = ("morgan_rf", "morgan_rf_blind", "morgan_rf_em")


DROPOUT_ENCODERS = (
    "chienn", "chienn_ez", "openpom_mpnnpom", "openpom_mpnnpom_stereo",
    "dmpnn", "dmpnn_stereo",
    "molkg", "moleculeformer",
)


def build_encoder(name: str, n_tasks: int, **kwargs):
    if name == "morgan_rf":
        return MorganRFEncoder(n_tasks=n_tasks, **kwargs)
    if name == "morgan_rf_blind":
        return MorganRFEncoder(n_tasks=n_tasks, use_chirality=False, **kwargs)
    if name == "morgan_rf_em":


        return MorganRFEMEncoder(n_tasks=n_tasks, **kwargs)
    if name in ("chienn", "chienn_ez"):


        return ChiENNEncoder(n_tasks=n_tasks, ez=(name == "chienn_ez"), **kwargs)
    if name in ("openpom_mpnnpom", "openpom_mpnnpom_stereo"):


        from .mpnn import MPNNEncoder

        return MPNNEncoder(n_tasks=n_tasks, stereo=(name.endswith("_stereo")),
                           **kwargs)
    if name in ("dmpnn", "dmpnn_stereo"):


        from .dmpnn import DMPNNEncoder

        return DMPNNEncoder(n_tasks=n_tasks, stereo=(name.endswith("_stereo")),
                            **kwargs)
    if name == "molkg":
        from .molkg import MolKGNNEncoder

        return MolKGNNEncoder(n_tasks=n_tasks, **kwargs)
    if name == "moleculeformer":


        from .moleculeformer import MoleculeFormerEncoder

        return MoleculeFormerEncoder(n_tasks=n_tasks, **kwargs)
    raise KeyError(f"unknown encoder {name!r}")

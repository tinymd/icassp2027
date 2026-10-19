"""Define the feature/collation/forward contract shared by Torch and forest backbones."""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence

import numpy as np

BatchLike = Any


class Encoder(ABC):


    n_tasks: int


    stereo_sensitive: bool = True

    is_torch: bool = False

    @abstractmethod
    def featurize(self, smiles: str) -> Optional[Any]:
        pass

    @abstractmethod
    def collate(self, items: Sequence[Any]) -> BatchLike:
        pass

    @abstractmethod
    def forward(self, batch: BatchLike):
        pass

    def featurize_many(self, smiles: Sequence[str]) -> List[Optional[Any]]:
        return [self.featurize(s) for s in smiles]

    def batch_to(self, batch: BatchLike, device) -> BatchLike:
        if hasattr(batch, "to"):
            return batch.to(device)
        return batch


class TorchEncoder(Encoder):

    is_torch = True

    def __init__(self):
        self.module = None

    def parameters(self):
        return self.module.parameters()

    def train(self, mode: bool = True):
        self.module.train(mode)
        return self

    def eval(self):
        self.module.eval()
        return self

    def to(self, device):
        self.module.to(device)
        return self

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, sd):
        return self.module.load_state_dict(sd)

    def __call__(self, batch):
        return self.forward(batch)


def stack_optional(
    items: Sequence[Optional[np.ndarray]],
) -> "tuple[np.ndarray, np.ndarray]":
    ok = np.array([x is not None for x in items], dtype=bool)
    if not ok.any():
        return np.zeros((0, 0), dtype=np.float32), ok
    kept = np.stack([x for x in items if x is not None]).astype(np.float32)
    return kept, ok

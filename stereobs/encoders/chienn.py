"""Adapt upstream ChiENN to candidate batches, optionally preserving double-bond E/Z features."""

import sys
from typing import Any, List, Optional, Sequence

import torch

from .. import config
from .base import TorchEncoder

if config.CHIENN_REPO not in sys.path:
    sys.path.insert(0, config.CHIENN_REPO)


class ChiENNEncoder(TorchEncoder):

    stereo_sensitive = True

    def __init__(
        self,
        n_tasks: int,
        k_neighbors: int = 3,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.0,
        ez: bool = False,
        in_node_dim: Optional[int] = None,
        seed: int = 0,
    ):
        super().__init__()
        from chienn.model.chienn_model import ChiENNModel

        from ..dataset.featurize import chienn_edge_node_dim

        expect = chienn_edge_node_dim(ez)


        if in_node_dim is None:
            in_node_dim = expect
        elif in_node_dim != expect:
            raise ValueError(
                f"in_node_dim={in_node_dim} with ez={ez} builds a "
                f"{in_node_dim}-wide first layer over {expect}-wide inputs "
                f"(see featurize.CHIENN_FEATURE_DIMS)"
            )
        torch.manual_seed(seed)
        self.n_tasks = n_tasks
        self.k_neighbors = k_neighbors
        self.ez = ez
        self.module = ChiENNModel(
            k_neighbors=k_neighbors,
            in_node_dim=in_node_dim,
            hidden_dim=hidden_dim,
            out_dim=n_tasks,
            n_layers=n_layers,
            dropout=dropout,
        )

    def featurize(self, smiles: str) -> Optional[Any]:
        from ..dataset.featurize import chienn_featurize_one

        try:
            data = chienn_featurize_one(smiles, ez=self.ez)
        except Exception:
            return None
        if data is None or data.x is None or data.x.shape[0] == 0:
            return None
        return data

    def collate(self, items: Sequence[Any]) -> Any:
        from chienn.data.featurize import collate_with_circle_index

        return collate_with_circle_index(list(items), k_neighbors=self.k_neighbors)

    def forward(self, batch: Any) -> torch.Tensor:
        view = batch.clone() if hasattr(batch, "clone") else batch
        view.x = batch.x.clone()
        out = self.module(view)
        return out.view(out.shape[0], -1)


def featurization_report(items: Sequence[Optional[Any]], smiles: Sequence[str]) -> dict:
    failed = [s for s, it in zip(smiles, items) if it is None]
    return {
        "n": len(items),
        "n_failed": len(failed),
        "pct_failed": 100.0 * len(failed) / max(len(items), 1),
        "examples": failed[:10],
    }

"""Adapt the upstream OpenPOM message-passing backbone to the common encoder contract."""

from typing import Any, List, Optional, Sequence

import numpy as np
import torch

from .base import TorchEncoder


class MPNNEncoder(TorchEncoder):

    def __init__(
        self,
        n_tasks: int,
        node_out_feats: int = 64,
        edge_hidden_feats: int = 128,
        num_step_message_passing: int = 3,
        readout_type: str = "set2set",
        num_step_set2set: int = 6,
        num_layer_set2set: int = 3,
        ffn_hidden_list: Optional[List[int]] = None,
        dropout: float = 0.0,
        seed: int = 0,
        stereo: bool = False,
    ):
        super().__init__()
        from openpom.models.mpnn_pom import MPNNPOM

        from ..dataset.featurize import GRAPH_FEATURE_DIMS, graph_featurizer

        torch.manual_seed(seed)
        self.n_tasks = n_tasks
        self.stereo = stereo


        self._feat = graph_featurizer(stereo=stereo)
        n_atom, n_bond = GRAPH_FEATURE_DIMS[bool(stereo)]
        self.module = MPNNPOM(
            n_tasks=n_tasks,
            node_out_feats=node_out_feats,
            edge_hidden_feats=edge_hidden_feats,
            num_step_message_passing=num_step_message_passing,
            readout_type=readout_type,
            num_step_set2set=num_step_set2set,
            num_layer_set2set=num_layer_set2set,
            ffn_hidden_list=ffn_hidden_list or [392],
            ffn_dropout_p=dropout,
            mode="classification",
            n_classes=1,


            number_atom_features=n_atom,
            number_bond_features=n_bond,
        )

    def featurize(self, smiles: str) -> Optional[Any]:
        try:
            out = self._feat.featurize([smiles])
        except Exception:
            return None
        if len(out) == 0 or not hasattr(out[0], "num_nodes") or out[0].num_nodes == 0:
            return None
        return out[0]

    def collate(self, items: Sequence[Any]) -> Any:
        import dgl

        graphs = [g.to_dgl_graph(self_loop=False) for g in items]
        return dgl.batch(graphs)

    def batch_to(self, batch: Any, device) -> Any:
        if isinstance(device, torch.device) and device.type == "cuda":
            torch.cuda.set_device(device)
        return batch.to(device) if hasattr(batch, "to") else batch

    def forward(self, batch: Any) -> torch.Tensor:
        dev = getattr(self, "_device", None)
        if isinstance(dev, torch.device) and dev.type == "cuda":
            torch.cuda.set_device(dev)
        out = self.module(batch)
        logits = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else out
        return logits.view(logits.shape[0], -1)

    def to(self, device):
        if isinstance(device, torch.device) and device.type == "cuda":
            torch.cuda.set_device(device)
        self.module.to(device)
        self._device = device
        return self

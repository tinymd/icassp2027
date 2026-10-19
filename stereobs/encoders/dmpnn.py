"""Implement directed bond message passing with optional stereo features and gain scheduling."""

from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import TorchEncoder


READOUTS = ("mean", "attn")


class DMPNNNet(nn.Module):

    def __init__(
        self,
        n_atom: int,
        n_bond: int,
        n_tasks: int,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        ffn_hidden: Optional[int] = None,
        stereo: bool = False,
        n_blind: Optional[Tuple[int, int]] = None,
        readout: str = "mean",
        attn_dim: int = 128,
    ):
        super().__init__()
        self.depth = depth
        self.dropout = dropout
        self.n_atom = n_atom
        self.n_bond = n_bond
        self.stereo = stereo


        self.n_blind = n_blind
        if stereo and n_blind is None:
            raise ValueError(
                "stereo=True needs n_blind=(n_atom, n_bond) of the blind layout; "
                "without it the stereo-channel gain has nowhere to attach"
            )


        self.stereo_beta = 1.0


        self.W_i = nn.Linear(n_atom + n_bond, hidden)
        self.W_h = nn.Linear(hidden, hidden)


        self.W_o = nn.Linear(n_atom + hidden, hidden)

        h = ffn_hidden or hidden
        self.ffn = nn.Sequential(
            nn.Linear(hidden, h),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h, n_tasks),
        )


        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.readout = readout
        self.attn_dim = int(attn_dim)
        if readout == "attn":
            self.attn_V = nn.Linear(hidden, self.attn_dim)
            self.attn_U = nn.Linear(hidden, self.attn_dim)
            self.attn_w = nn.Linear(self.attn_dim, 1)


            nn.init.zeros_(self.attn_w.weight)
            nn.init.zeros_(self.attn_w.bias)

    def _scatter(self, n_nodes: int, index: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        out = h.new_zeros(n_nodes, h.shape[1])
        return out.index_add_(0, index, h)

    def forward(self, g) -> torch.Tensor:
        src, dst = g.edges()
        n_nodes = g.num_nodes()
        rev = g.edge_ids(dst, src)


        x, edge_attr = g.ndata["x"], g.edata["edge_attr"]
        if self.stereo and self.stereo_beta != 1.0:
            n_blind_a, n_blind_b = self.n_blind
            x = torch.cat(
                [x[:, :n_blind_a], x[:, n_blind_a:] * self.stereo_beta], dim=1
            )
            edge_attr = torch.cat(
                [edge_attr[:, :n_blind_b],
                 edge_attr[:, n_blind_b:] * self.stereo_beta], dim=1
            )

        h0 = F.relu(self.W_i(torch.cat([x[src], edge_attr], dim=1)))
        h = h0
        for _ in range(self.depth):


            agg = self._scatter(n_nodes, dst, h)
            h = F.relu(h0 + self.W_h(agg[src] - h[rev]))
            h = F.dropout(h, self.dropout, self.training)

        agg = self._scatter(n_nodes, dst, h)
        node = F.relu(self.W_o(torch.cat([x, agg], dim=1)))


        node = F.dropout(node, self.dropout, self.training)
        import dgl

        if self.readout == "attn":


            gate = torch.tanh(self.attn_V(node)) * torch.sigmoid(self.attn_U(node))
            gate = F.dropout(gate, self.dropout, self.training)
            g.ndata["_dmpnn_attn"] = self.attn_w(gate)


            alpha = dgl.softmax_nodes(g, "_dmpnn_attn")
            g.ndata["_dmpnn_pool"] = node * alpha
            pooled = dgl.sum_nodes(g, "_dmpnn_pool")
        else:
            g.ndata["_dmpnn_node"] = node
            pooled = dgl.mean_nodes(g, "_dmpnn_node")
        return self.ffn(pooled)


class DMPNNEncoder(TorchEncoder):

    def __init__(
        self,
        n_tasks: int,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        seed: int = 0,
        stereo: bool = False,
        stereo_beta_warm_epochs: int = 0,
        stereo_beta_ramp_epochs: int = 0,
        readout: str = "mean",
        attn_dim: int = 128,
    ):
        super().__init__()
        from ..dataset.featurize import GRAPH_FEATURE_DIMS, graph_featurizer

        torch.manual_seed(seed)
        self.n_tasks = n_tasks
        self.stereo = stereo


        self.stereo_beta_warm_epochs = int(stereo_beta_warm_epochs)
        self.stereo_beta_ramp_epochs = int(stereo_beta_ramp_epochs)


        readout = str(readout)
        attn_dim = int(attn_dim)


        self._feat = graph_featurizer(stereo=stereo)
        n_atom, n_bond = GRAPH_FEATURE_DIMS[bool(stereo)]
        self.module = DMPNNNet(
            n_atom=n_atom,
            n_bond=n_bond,
            n_tasks=n_tasks,
            hidden=hidden,
            depth=depth,
            dropout=dropout,
            stereo=stereo,
            n_blind=GRAPH_FEATURE_DIMS[False],
            readout=readout,
            attn_dim=attn_dim,
        )

    def set_stereo_beta(self, beta: float) -> None:
        self.module.stereo_beta = float(beta)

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
        return out.view(out.shape[0], -1)

    def to(self, device):
        if isinstance(device, torch.device) and device.type == "cuda":
            torch.cuda.set_device(device)
        self.module.to(device)
        self._device = device
        return self

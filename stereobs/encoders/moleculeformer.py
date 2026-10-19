"""Adapt the retained MoleculeFormer 3D diagnostic backbone and feature/batch contract."""

from itertools import combinations_with_replacement
from typing import Any, Optional, Sequence

import numpy as np
import torch
from einops import rearrange, repeat
from rdkit import Chem
from rdkit.Chem import AllChem
from torch import einsum, nn
from torch_geometric.nn import GCNConv

from .base import TorchEncoder


ELEMENTS = ["C", "O", "S", "N", "H"]
_ELEMENT_PAIRS = [c for c in combinations_with_replacement(ELEMENTS, 2)
                  if c != ("H", "H")]
_ELEMENT_PAIRS.extend([("C", "P"), ("C", "F"), ("C", "Cl"), ("C", "Br"),
                       ("C", "I"), ("C", "Na"), ("C", "K"), ("C", "Mg"),
                       ("C", "B"), ("C", "Se")])
BOND_PAIR_LABELS = {pair: idx for idx, pair in enumerate(_ELEMENT_PAIRS)}

ATOM_TYPE_MAX = 100
ATOM_FEATURE_DIM = 136
ATOM_SCALAR_DIM = ATOM_FEATURE_DIM - 3
BOND_FEATURE_DIM = 37
BOND_SCALAR_DIM = BOND_FEATURE_DIM - 3


BOND_TYPE_LABELS = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
                    Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
BOND_IN_RING_LABELS = [True, False]
ATOM_DEGREE_LABELS = [0, 1, 2, 3, 4, 5]
ATOM_CHARGE_LABELS = [-1, -2, 1, 2, 0]

ATOM_CHIRAL_LABELS = [0, 1, 2, 3]
ATOM_HYDROGEN_LABELS = [0, 1, 2, 3, 4]
ATOM_HYBRIDIZATION_LABELS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]


FP_BLOCK_DIMS = {"pubchem": 881, "maccs": 166, "ecfp": 2048}
FP_DIM = sum(FP_BLOCK_DIMS.values())


CONFORMER_SEED = 0


def _one_hot_unk(key: Any, labels: Sequence[Any]) -> list:
    encoding = [0] * (len(labels) + 1)
    index = labels.index(key) if key in labels else -1
    encoding[index] = 1
    return encoding


def _bond_pair_label(bond) -> int:
    symbols = tuple(sorted([bond.GetBeginAtom().GetSymbol(),
                            bond.GetEndAtom().GetSymbol()]))
    return BOND_PAIR_LABELS.get(symbols, -1)


def _atom_position(mol, atom_index: int) -> list:
    if mol is None or mol.GetNumConformers() == 0:
        return [0.0, 0.0, 0.0]
    pos = mol.GetConformer().GetAtomPosition(atom_index)
    return [pos.x, pos.y, pos.z]


def _bond_direction(mol, bond) -> list:
    if mol is None or mol.GetNumConformers() == 0:
        return [0.0, 0.0, 0.0]
    pos1 = mol.GetConformer().GetAtomPosition(bond.GetBeginAtom().GetIdx())
    pos2 = mol.GetConformer().GetAtomPosition(bond.GetEndAtom().GetIdx())
    delta = np.array([pos2.x, pos2.y, pos2.z]) - np.array([pos1.x, pos1.y, pos1.z])
    norm = np.linalg.norm(delta)
    return list(delta / norm) if norm > 0 else [0.0, 0.0, 0.0]


def _atom_feature(mol, atom, has_3d: bool) -> list:
    feature = (_one_hot_unk(atom.GetAtomicNum() - 1, list(range(ATOM_TYPE_MAX)))
               + _one_hot_unk(atom.GetTotalDegree(), ATOM_DEGREE_LABELS)
               + _one_hot_unk(atom.GetFormalCharge(), ATOM_CHARGE_LABELS)
               + _one_hot_unk(int(atom.GetChiralTag()), ATOM_CHIRAL_LABELS)
               + _one_hot_unk(int(atom.GetTotalNumHs()), ATOM_HYDROGEN_LABELS)
               + _one_hot_unk(int(atom.GetHybridization()), ATOM_HYBRIDIZATION_LABELS)
               + [1 if atom.GetIsAromatic() else 0]
               + [atom.GetMass() * 0.01])
    if has_3d:
        feature = feature + _atom_position(mol, atom.GetIdx())
    else:
        feature = feature + [0.0, 0.0, 0.0]
    return feature


def _bond_feature(mol, bond, has_3d: bool) -> list:
    feature = (_one_hot_unk(bond.GetBondType(), BOND_TYPE_LABELS)
               + _one_hot_unk(_bond_pair_label(bond), list(range(len(_ELEMENT_PAIRS))))
               + _one_hot_unk(bond.IsInRing(), BOND_IN_RING_LABELS))
    direction = _bond_direction(mol, bond) if has_3d else [0.0, 0.0, 0.0]
    return feature + [direction[0]]


def embed_3d(mol, force_field: str = "MMFF", seed: int = CONFORMER_SEED):
    try:
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDG()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
        if force_field == "UFF":
            AllChem.UFFOptimizeMolecule(mol)
        elif force_field == "MMFF":
            AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")
        return mol
    except Exception:
        return None


_FINGERPRINT_CACHE: dict = {}


def _fingerprint_block(name: str):
    if name not in _FINGERPRINT_CACHE:
        from skfp.fingerprints import (ECFPFingerprint, MACCSFingerprint,
                                       PubChemFingerprint)

        _FINGERPRINT_CACHE[name] = {
            "pubchem": PubChemFingerprint,
            "maccs": MACCSFingerprint,
            "ecfp": ECFPFingerprint,
        }[name]()
    return _FINGERPRINT_CACHE[name]


def fingerprint_vector(mol) -> np.ndarray:
    blocks = [_fingerprint_block(name).transform([mol])[0]
              for name in ("pubchem", "maccs", "ecfp")]
    return np.concatenate(blocks).astype(np.float32)


def _desalt_like_chienn(mol):
    if mol is None or len(Chem.GetMolFrags(mol)) == 1:
        return mol
    return Chem.MolFromSmiles(Chem.MolToSmiles(mol).split(".")[0])


def featurize_molecule(smiles: str, force_field: str = "MMFF",
                       seed: int = CONFORMER_SEED) -> Optional[dict]:
    mol = Chem.MolFromSmiles(smiles)
    mol = _desalt_like_chienn(mol)
    if mol is None:
        return None
    n_atoms = mol.GetNumAtoms()
    n_bonds = mol.GetNumBonds()
    if n_atoms == 0:
        return None

    mol_3d = embed_3d(mol, force_field=force_field, seed=seed)
    has_3d = mol_3d is not None
    source = mol_3d if has_3d else mol

    atom_rows = [_atom_feature(source, source.GetAtomWithIdx(i), has_3d)
                 for i in range(n_atoms)]
    bond_rows = [_bond_feature(source, source.GetBondWithIdx(j), has_3d)
                 for j in range(n_bonds)]


    atom_edges = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        atom_edges.extend([[a, b], [b, a]])


    bond_ends = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                 for bond in mol.GetBonds()]
    bond_edges = []
    for m in range(len(bond_ends)):
        for n in range(m + 1, len(bond_ends)):
            if set(bond_ends[m]) & set(bond_ends[n]):
                bond_edges.extend([[m, n], [n, m]])

    return {
        "atom_scalar": torch.tensor(
            [row[:ATOM_SCALAR_DIM] for row in atom_rows], dtype=torch.float32),
        "atom_coords": torch.tensor(
            [row[-3:] for row in atom_rows], dtype=torch.float32),


        "atom_edge_index": _edge_tensor(atom_edges),
        "bond_scalar": torch.tensor(
            bond_rows, dtype=torch.float32) if bond_rows
        else torch.zeros(0, BOND_SCALAR_DIM),
        "bond_edge_index": _edge_tensor(bond_edges),
        "fingerprint": torch.from_numpy(fingerprint_vector(mol)),
        "has_3d": has_3d,
    }


def _edge_tensor(pairs: Sequence[Sequence[int]]) -> torch.Tensor:
    if not pairs:
        return torch.tensor([], dtype=torch.long).t().contiguous()
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def _exists(val) -> bool:
    return val is not None


class Attention(nn.Module):

    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x, context):
        h = self.heads
        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
        attn = (einsum("b h i d, b h j d -> b h i j", q, k) * self.scale).softmax(dim=-1)
        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        return self.to_out(rearrange(out, "b h n d -> b n (h d)", h=h))


class GlobalLinearAttention(nn.Module):

    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        self.norm_seq = nn.LayerNorm(dim)
        self.norm_queries = nn.LayerNorm(dim)
        self.attn1 = Attention(dim, heads, dim_head)
        self.attn2 = Attention(dim, heads, dim_head)

        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x, queries):
        res_x, res_queries = x, queries
        x, queries = self.norm_seq(x), self.norm_queries(queries)

        induced = self.attn1(queries, x)
        out = self.attn2(x, induced)

        x = out + res_x
        queries = induced + res_queries
        return self.ff(x) + x, queries


class EGNN(nn.Module):

    def __init__(self, dim, edge_dim=0, m_dim=16, dropout=0.0, init_eps=1e-3,
                 coor_weights_clamp_value=None):
        super().__init__()
        edge_input_dim = (dim * 2) + edge_dim + 1
        dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, edge_input_dim * 2),
            dropout_layer,
            nn.SiLU(),
            nn.Linear(edge_input_dim * 2, m_dim),
            nn.SiLU(),
        )
        self.node_norm = nn.LayerNorm(dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(dim + m_dim, dim * 2),
            dropout_layer,
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.coors_mlp = nn.Sequential(
            nn.Linear(m_dim, m_dim * 4),
            dropout_layer,
            nn.SiLU(),
            nn.Linear(m_dim * 4, 1),
        )
        self.coor_weights_clamp_value = coor_weights_clamp_value


        self.init_eps = init_eps
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if type(module) in {nn.Linear}:
            nn.init.normal_(module.weight, std=self.init_eps)

    def forward(self, feats, coors, edges=None):
        rel_coors = rearrange(coors, "b i d -> b i () d") - rearrange(coors, "b j d -> b () j d")
        rel_dist = (rel_coors ** 2).sum(dim=-1, keepdim=True)

        feats_i, feats_j = torch.broadcast_tensors(
            rearrange(feats, "b i d -> b i () d"), rearrange(feats, "b j d -> b () j d"))

        edge_input = torch.cat((feats_i, feats_j, rel_dist), dim=-1)
        if _exists(edges):
            edge_input = torch.cat((edge_input, edges), dim=-1)

        m_ij = self.edge_mlp(edge_input)

        coor_weights = rearrange(self.coors_mlp(m_ij), "b i j () -> b i j")
        if _exists(self.coor_weights_clamp_value):
            clamp_value = self.coor_weights_clamp_value
            coor_weights.clamp_(min=-clamp_value, max=clamp_value)
        coors_out = einsum("b i j, b i j c -> b i c", coor_weights, rel_coors) + coors

        m_i = m_ij.sum(dim=-2)
        node_out = self.node_mlp(
            torch.cat((self.node_norm(feats), m_i), dim=-1)) + feats
        return node_out, coors_out


class EGNNNetwork(nn.Module):

    def __init__(self, *, depth, dim, edge_dim=0, global_linear_attn_every=0,
                 global_linear_attn_heads=8, global_linear_attn_dim_head=64,
                 num_global_tokens=4, **egnn_kwargs):
        super().__init__()
        has_global_attn = global_linear_attn_every > 0
        self.global_tokens = (nn.Parameter(torch.randn(num_global_tokens, dim))
                              if has_global_attn else None)

        self.layers = nn.ModuleList([])
        for ind in range(depth):
            is_global_layer = has_global_attn and (ind % global_linear_attn_every) == 0
            self.layers.append(nn.ModuleList([
                GlobalLinearAttention(dim=dim, heads=global_linear_attn_heads,
                                      dim_head=global_linear_attn_dim_head)
                if is_global_layer else None,
                EGNN(dim=dim, edge_dim=edge_dim, **egnn_kwargs),
            ]))

    def forward(self, feats, coors, edges=None):
        b = feats.shape[0]
        global_tokens = (repeat(self.global_tokens, "n d -> b n d", b=b)
                         if _exists(self.global_tokens) else None)
        for global_attn, egnn in self.layers:
            if _exists(global_attn):
                feats, global_tokens = global_attn(feats, global_tokens)
            feats, coors = egnn(feats, coors, edges=edges)
        return feats, coors, global_tokens


class EGNN3DNet(nn.Module):

    def __init__(self, dim, depth=3, num_global_tokens=4,
                 coor_weights_clamp_value=2.0, global_linear_attn_every=1):
        super().__init__()
        self.egnn_net = EGNNNetwork(
            dim=dim, edge_dim=1, depth=depth,
            coor_weights_clamp_value=coor_weights_clamp_value,
            global_linear_attn_every=global_linear_attn_every,
            num_global_tokens=num_global_tokens,
        )

    @staticmethod
    def adjacency(feats, edge_index):
        n = feats.size(0)
        if n == 1:
            return torch.ones(1, 1, device=feats.device, dtype=feats.dtype)
        adj = torch.zeros(n, n, device=feats.device, dtype=feats.dtype)
        if edge_index.numel() != 0:
            adj[edge_index[0], edge_index[1]] = 1
        return adj

    def forward(self, feats, coors, edge_index):
        edges = self.adjacency(feats, edge_index)
        return self.egnn_net(feats=feats.unsqueeze(0), coors=coors.unsqueeze(0),
                             edges=edges.unsqueeze(0).unsqueeze(-1))


class TransformerEncoderWithCLS(nn.Module):

    def __init__(self, d_model=100, nhead=4, num_layers=2, dim_feedforward=200,
                 dropout=0.1, trainable_cls_token=False):
        super().__init__()
        token = torch.randn(1, d_model)
        if trainable_cls_token:
            self.cls_token = nn.Parameter(token)
        else:
            self.register_buffer("cls_token", token)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer,
                                                         num_layers=num_layers)

    def forward(self, src):
        out = self.transformer_encoder(torch.cat([self.cls_token, src], dim=0))
        return out[0:1, :]


class GCNOne(nn.Module):

    def __init__(self, nfeat, atom_dim=100, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.initial_conv = GCNConv(nfeat, atom_dim)
        self.fnn = nn.Linear(in_features=nfeat, out_features=atom_dim, bias=True)
        self.conv1 = GCNConv(atom_dim, atom_dim)
        self.conv2 = GCNConv(atom_dim, atom_dim)
        self.residual_fc1 = (nn.Linear(nfeat, atom_dim) if nfeat != atom_dim
                             else nn.Identity())
        self.residual_fc2 = nn.Linear(atom_dim, atom_dim)

    def forward(self, x, edge_index):
        if len(edge_index) == 0:
            return self.fnn(x)

        hidden = self.initial_conv(x, edge_index)
        hidden = torch.relu(hidden)
        hidden = self.dropout(hidden)
        hidden = torch.relu(hidden + self.residual_fc1(x))

        hidden = torch.tanh(self.conv1(hidden, edge_index))
        hidden = torch.relu(hidden + self.residual_fc2(hidden))

        return torch.tanh(self.conv2(hidden, edge_index))


class FPN(nn.Module):

    def __init__(self, hidden_dim=100, fp_2_dim=512, fp_dim=FP_DIM, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(fp_dim, fp_2_dim)
        self.fc2 = nn.Linear(fp_2_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.act = nn.ReLU()

    def forward(self, fingerprint):
        out = self.act(self.fc1(fingerprint))
        return self.fc2(self.act(self.dropout(out)))


class MoleculeFormerNet(nn.Module):

    def __init__(self, n_tasks: int, hidden_size: int = 100, fp_2_dim: int = 512,
                 dropout: float = 0.0, fp_dim: int = FP_DIM,
                 atom_scalar_dim: int = ATOM_SCALAR_DIM,
                 bond_scalar_dim: int = BOND_SCALAR_DIM,
                 egnn_depth: int = 3, num_global_tokens: int = 4,
                 trainable_cls_token: bool = False):
        super().__init__()
        self.linear_dim = hidden_size
        self.atom_3d_net = EGNN3DNet(dim=hidden_size, depth=egnn_depth,
                                     num_global_tokens=num_global_tokens)
        self.bond_3d_net = TransformerEncoderWithCLS(
            d_model=hidden_size, trainable_cls_token=trainable_cls_token)
        self.gcn_atom = GCNOne(atom_scalar_dim, atom_dim=hidden_size, dropout=dropout)
        self.gcn_bond = GCNOne(bond_scalar_dim, atom_dim=hidden_size, dropout=dropout)
        self.fpn = FPN(hidden_dim=hidden_size, fp_2_dim=fp_2_dim, fp_dim=fp_dim,
                       dropout=dropout)


        atom_weights = torch.rand(num_global_tokens, 1)
        if trainable_cls_token:
            self.weights_atom = nn.Parameter(atom_weights)
        else:
            self.register_buffer("weights_atom", atom_weights)


        self.register_buffer("weights_bond", torch.rand(num_global_tokens, 1))

        self.ffn_atom_bond = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(in_features=hidden_size * 2, out_features=hidden_size, bias=True),
        )
        self.ffn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features=hidden_size * 2, out_features=hidden_size * 2, bias=True),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(in_features=hidden_size * 2, out_features=n_tasks, bias=True),
        )

    def forward(self, batch: Sequence[dict]) -> torch.Tensor:
        rows = []
        for item in batch:
            atom_scalar = self.gcn_atom(item["atom_scalar"], item["atom_edge_index"])
            atom_scalar, _, global_tokens = self.atom_3d_net(
                atom_scalar, item["atom_coords"], item["atom_edge_index"])
            atom_cls = torch.sum(global_tokens[0] * self.weights_atom,
                                 dim=0, keepdim=True)

            if item["bond_scalar"].shape[0] != 0:
                bond_scalar = self.gcn_bond(item["bond_scalar"],
                                            item["bond_edge_index"])
                bond_cls = self.bond_3d_net(bond_scalar)
            else:
                bond_cls = torch.zeros(1, self.linear_dim,
                                       device=atom_cls.device, dtype=atom_cls.dtype)

            rows.append(torch.cat([atom_cls, bond_cls], dim=1))

        graph_cls = self.ffn_atom_bond(torch.cat(rows, dim=0))
        fused = torch.cat([graph_cls, self.fpn(
            torch.stack([item["fingerprint"] for item in batch]))], dim=1)

        return self.ffn(fused)


class MoleculeFormerEncoder(TorchEncoder):

    stereo_sensitive = True

    def __init__(self, n_tasks: int, hidden_size: int = 100, fp_2_dim: int = 512,
                 dropout: float = 0.0, force_field: str = "MMFF",
                 conformer_seed: int = CONFORMER_SEED, seed: int = 0,
                 trainable_cls_token: bool = False):
        super().__init__()
        torch.manual_seed(seed)
        self.n_tasks = n_tasks
        self.force_field = force_field
        self.conformer_seed = conformer_seed
        self.module = MoleculeFormerNet(
            n_tasks=n_tasks, hidden_size=hidden_size, fp_2_dim=fp_2_dim,
            dropout=dropout, trainable_cls_token=trainable_cls_token,
        )

    def featurize(self, smiles: str) -> Optional[Any]:
        item = featurize_molecule(smiles, force_field=self.force_field,
                                  seed=self.conformer_seed)
        if item is None or item["atom_scalar"].shape[0] == 0:
            return None
        return item

    def collate(self, items: Sequence[Any]) -> Any:
        return list(items)

    def batch_to(self, batch: Any, device) -> Any:
        return [{k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in item.items()} for item in batch]

    def forward(self, batch: Any) -> torch.Tensor:
        return self.module(batch)

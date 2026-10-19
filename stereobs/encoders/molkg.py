"""Implement the upstream MolKGNN geometry/chirality backbone and fused graph batching."""

from itertools import combinations, permutations
from typing import Any, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, CosineSimilarity, Dropout, Linear, Module, ModuleList
from torch.nn.parameter import Parameter
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, global_add_pool

from .base import TorchEncoder


swish = F.silu


MOLKG_NODE_DIM = 28
MOLKG_EDGE_DIM = 7
MOLKG_POS_DIM = 3


def _one_hot(val, options: List) -> List[bool]:
    if val not in options:
        val = options[-1]
    return [x == val for x in options]


def _atom_rep(atom) -> List[float]:
    features: List[float] = []

    features += _one_hot(atom.GetAtomicNum(),
                         [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53, 999])
    features += _one_hot(len(atom.GetNeighbors()), list(range(1, 5)))

    features.append(atom.GetFormalCharge())
    features.append(atom.IsInRing())
    features.append(atom.GetIsAromatic())
    features.append(atom.GetExplicitValence())
    features.append(atom.GetMass())


    gasteiger = float(atom.GetProp("_GasteigerCharge"))
    if gasteiger != gasteiger or gasteiger in (float("inf"), float("-inf")):
        gasteiger = 0.0
    features.append(gasteiger)

    gasteiger_h = float(atom.GetProp("_GasteigerHCharge"))
    if gasteiger_h != gasteiger_h or gasteiger_h in (float("inf"), float("-inf")):
        gasteiger_h = 0.0
    features.append(gasteiger_h)
    return features


def _extra_atom_features(all_atom_features: List[List[float]], mol) -> List[List[float]]:
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.EState import EStateIndices

    crippen = rdMolDescriptors._CalcCrippenContribs(mol)
    tpsa = rdMolDescriptors._CalcTPSAContribs(mol)
    asa = rdMolDescriptors._CalcLabuteASAContribs(mol)[0]
    estate = EStateIndices(mol)

    out = []
    for i, feature in enumerate(all_atom_features):
        feature.append(crippen[i][0])
        feature.append(crippen[i][1])
        feature.append(tpsa[i])
        feature.append(asa[i])
        feature.append(estate[i])
        out.append(feature)
    return out


def mol_to_data(mol, dim: int = MOLKG_POS_DIM) -> Optional[Data]:
    from rdkit.Chem import rdPartialCharges

    try:
        conf = mol.GetConformer()
    except Exception:
        return None

    rdPartialCharges.ComputeGasteigerCharges(mol)

    positions: List[List[float]] = []
    atom_features: List[List[float]] = []
    for i, atom in enumerate(mol.GetAtoms()):
        pos = conf.GetAtomPosition(i)
        positions.append([pos.x, pos.y, pos.z][:dim])
        atom_features.append(_atom_rep(atom))

    atom_features = _extra_atom_features(atom_features, mol)

    edge_list: List[List[int]] = []
    edge_attr: List[List[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        attr = list(_one_hot(bond.GetBondTypeAsDouble(), [1.0, 1.5, 2.0, 3.0]))
        attr.append(bond.GetIsAromatic())
        attr.append(bond.GetIsConjugated())
        attr.append(bond.IsInRing())


        edge_list.append([i, j])
        edge_attr.append(attr)
        edge_list.append([j, i])
        edge_attr.append(attr)

    if not edge_list:
        return None

    return ReceptiveFieldData(
        x=torch.tensor(atom_features, dtype=torch.float32),
        p=torch.tensor(positions, dtype=torch.float32),
        edge_index=torch.tensor(edge_list, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
    )


def desalt_like_chienn(mol) -> Optional[object]:
    from rdkit import Chem

    if mol is None or len(Chem.GetMolFrags(mol)) == 1:
        return mol
    fragment = Chem.MolToSmiles(mol).split(".")[0]
    return Chem.MolFromSmiles(fragment)


def smiles_to_data(smiles: str, seed: int = 0xF00D) -> Optional[Data]:
    from rdkit import Chem
    from rdkit.Chem import AllChem


    smiles = smiles.replace(r"/=", "=").replace(r"\=", "=")

    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    mol = desalt_like_chienn(mol)
    if mol is None:
        return None
    try:
        mol = Chem.AddHs(mol)


        if any(not 1 <= atom.GetDegree() <= 4 for atom in mol.GetAtoms()):
            return None
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
        AllChem.UFFOptimizeMolecule(mol)
    except Exception:
        return None
    return mol_to_data(mol)


class ReceptiveFieldData(Data):

    _INDEX_KEYS = tuple(
        f"{prefix}_deg{deg}"
        for prefix in ("selected_index", "nei_index")
        for deg in range(1, 5)
    )

    def __inc__(self, key, value, *args, **kwargs):
        if key in self._INDEX_KEYS:
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


class ReceptiveFieldsForDegree:

    def get_neighbor_index(self, edge_index, center_index):
        a = edge_index[0]
        b = a.unsqueeze(1) == center_index
        c = torch.nonzero(b)
        d = c[:, 0]
        return edge_index[1, d]

    def get_degree_index(self, x, edge_index):
        from torch_geometric.utils import degree

        return degree(edge_index[0], x.shape[0])

    def get_edge_attr_support_from_center_node(self, edge_attr, edge_index, center_index):
        a = edge_index[0]
        b = a.unsqueeze(1) == center_index
        c = torch.nonzero(b)
        d = c[:, 0]

        e = (d / 2).long()
        bond_id = torch.tensor([2 * x for x in e], device=a.device, dtype=torch.long)

        return torch.index_select(input=edge_attr, dim=0, index=bond_id)

    def convert_graph_to_receptive_field_for_degN(self, deg, deg_index, data):
        x, p = data.x, data.p
        edge_index, edge_attr = data.edge_index, data.edge_attr
        focal_index = (deg_index == deg).nonzero(as_tuple=True)[0]

        p_focal = torch.index_select(input=p, dim=0, index=focal_index)

        nei_index_list, nei_p_list, nei_edge_attr_list = [], [], []
        for i in range(len(focal_index)):
            nei_index = self.get_neighbor_index(edge_index, focal_index[i])
            nei_index_list.append(nei_index)
            nei_p_list.append(torch.index_select(p, 0, nei_index))
            nei_edge_attr_list.append(
                self.get_edge_attr_support_from_center_node(
                    edge_attr, edge_index, focal_index[i]
                )
            )

        if len(focal_index) != 0:
            nei_index = torch.stack(nei_index_list, dim=0).reshape(-1)
            nei_p = torch.stack(nei_p_list, dim=0)
            nei_edge_attr = torch.stack(nei_edge_attr_list, dim=0)
        else:
            nei_index = torch.empty(0, dtype=torch.long)
            nei_p = torch.empty(0)
            nei_edge_attr = torch.empty(0)

        return (p_focal, nei_p, nei_edge_attr, focal_index,
                nei_index.to(torch.long))

    def __call__(self, data: Data) -> Data:
        deg_index = self.get_degree_index(data.x, data.edge_index)
        for deg in range(1, 5):
            (p_focal, nei_p, nei_edge_attr, selected_index, nei_index) = \
                self.convert_graph_to_receptive_field_for_degN(deg, deg_index, data)
            data[f"p_focal_deg{deg}"] = p_focal
            data[f"nei_p_deg{deg}"] = nei_p
            data[f"nei_edge_attr_deg{deg}"] = nei_edge_attr
            data[f"selected_index_deg{deg}"] = selected_index
            data[f"nei_index_deg{deg}"] = nei_index
        return data


class KernelConv(Module):

    def __init__(self, L, D, num_supports, node_attr_dim, edge_attr_dim):
        super().__init__()
        init_kernel = Data(
            x_center=torch.randn(L, node_attr_dim),
            x_support=torch.randn(L, num_supports, node_attr_dim),
            edge_attr_support=torch.randn(L, num_supports, edge_attr_dim),
            p_support=torch.randn(L, num_supports, D),
        )
        self.num_kernels = init_kernel.x_center.shape[0]

        self.x_center = Parameter(init_kernel.x_center)
        self.x_support = Parameter(init_kernel.x_support)
        self.edge_attr_support = Parameter(init_kernel.edge_attr_support)
        self.p_support = Parameter(init_kernel.p_support)

        self.length_sc_weight = Parameter(torch.tensor(0.2))
        self.angle_sc_weight = Parameter(torch.tensor(0.2))
        self.center_attr_sc_weight = Parameter(torch.tensor(0.2))
        self.support_attr_sc_weight = Parameter(torch.tensor(0.2))
        self.edge_attr_support_sc_weight = Parameter(torch.tensor(0.2))

    def get_num_kernels(self):
        return self.num_kernels

    def permute(self, x):
        degree = x.shape[1]
        if degree != 4:
            orders = list(permutations(range(degree)))
        else:
            orders = [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2),
                      (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
                      (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1),
                      (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0)]
        return torch.stack([x[:, torch.tensor(o), :] for o in orders], dim=1)

    def calculate_average_similarity_score(self, tensor1, tensor2,
                                           sim_dim=None, avg_dim=None):
        if sim_dim >= 0 or (avg_dim is not None and avg_dim >= 0):
            raise NotImplementedError("sim_dim and avg_dim must be negative")
        cos = CosineSimilarity(dim=sim_dim)
        sc = cos(tensor1, tensor2)
        if avg_dim is not None:
            if sim_dim > avg_dim:
                avg_dim = avg_dim - sim_dim
            sc = torch.mean(sc, dim=avg_dim)
        return sc

    def get_the_permutation_with_best_alignment_id(self, input_tensor, best_alignment_id):
        permuted_input = self.permute(input_tensor)
        alignment_for_all_kernels = permuted_input.unbind()
        id_for_all_kernels = best_alignment_id.unbind()
        res_list = []
        for i, alignment_each_kernel in enumerate(alignment_for_all_kernels):
            res_list.append(alignment_each_kernel[id_for_all_kernels[i], :, :])
        return torch.stack(res_list)

    def get_support_attribute_score(self, x_nei, x_support):
        res_permute = []
        x_support_permute_list = x_support.unbind(dim=1)
        x_nei = x_nei.unsqueeze(0).expand(x_support.shape[0], x_nei.shape[0],
                                          x_nei.shape[1], x_nei.shape[2])
        for x_support_permute in x_support_permute_list:
            x_support_permute = x_support_permute.unsqueeze(1).expand(x_nei.shape)
            sc = self.calculate_average_similarity_score(
                x_nei, x_support_permute, sim_dim=-1, avg_dim=-2)
            res_permute.append(sc)
        return torch.stack(res_permute, dim=1)

    def get_center_attribute_score(self, x_focal, x_center):
        x_focal = x_focal.unsqueeze(0).expand(x_center.shape[0], x_focal.shape[0],
                                              x_focal.shape[1])
        x_center = x_center.unsqueeze(1).expand(x_focal.shape)
        return self.calculate_average_similarity_score(x_focal, x_center, sim_dim=-1)

    def get_edge_attribute_score(self, edge_attr_nei, edge_attr_support):
        return self.calculate_average_similarity_score(
            edge_attr_nei, edge_attr_support, sim_dim=-1, avg_dim=-2)

    def get_chirality_sign(self, p_nei, x_nei, p_support):
        with torch.no_grad():

            is_chiral = torch.ones(x_nei.shape[0], dtype=torch.bool,
                                   device=x_nei.device)
            for i, j in combinations(range(4), 2):
                is_chiral &= ~torch.eq(x_nei[:, i], x_nei[:, j]).all(dim=-1)


            def handedness(v):
                return torch.sign(torch.sum(
                    v[..., 2, :] * torch.linalg.cross(v[..., 0, :], v[..., 1, :]),
                    dim=-1))

            agree = handedness(p_support) == handedness(p_nei).unsqueeze(0)
            sign = torch.where(agree, 1, -1)
            return torch.where(is_chiral.unsqueeze(0), sign,
                               torch.ones_like(sign))

    def calculate_total_score(self, x_focal, p_focal, x_neighbor, p_neighbor,
                              edge_attr_neighbor, is_last_layer=False):


        p_neighbor = p_neighbor - p_focal.unsqueeze(1)

        deg = self.p_support.shape[-2]

        permuted_x_support = self.permute(self.x_support)
        support_attr_sc = self.get_support_attribute_score(x_neighbor,
                                                           permuted_x_support)
        best_support_attr_sc, best_support_attr_sc_index = torch.max(
            support_attr_sc, dim=1)

        best_p_support = self.get_the_permutation_with_best_alignment_id(
            self.p_support, best_support_attr_sc_index)

        center_attr_sc = self.get_center_attribute_score(x_focal, self.x_center)

        selected_index = best_support_attr_sc_index.unsqueeze(-1).unsqueeze(-1).expand(
            best_support_attr_sc_index.shape[0], best_support_attr_sc_index.shape[1],
            self.edge_attr_support.shape[-2], self.edge_attr_support.shape[-1])
        permuted_edge_attr_support = self.permute(self.edge_attr_support)
        best_edge_attr_support = torch.gather(permuted_edge_attr_support, 1,
                                              selected_index)
        edge_attr_support_sc = self.get_edge_attribute_score(edge_attr_neighbor,
                                                             best_edge_attr_support)


        chirality_sign = 1
        if deg == 4 and is_last_layer:
            chirality_sign = self.get_chirality_sign(p_neighbor, x_neighbor,
                                                     best_p_support)

        exp_support = torch.exp(self.support_attr_sc_weight)
        exp_center = torch.exp(self.center_attr_sc_weight)
        exp_edge = torch.exp(self.edge_attr_support_sc_weight)
        denominator = exp_support + exp_center + exp_edge

        sc = (best_support_attr_sc * (exp_support / denominator)
              + center_attr_sc * (exp_center / denominator)
              + edge_attr_support_sc * (exp_edge / denominator)) / (
                  exp_support / denominator + exp_center / denominator
                  + exp_edge / denominator)
        if deg == 4:
            sc = sc * chirality_sign
        return sc

    def forward(self, is_last_layer, data):
        if data.p_focal.shape[-1] != self.p_support.shape[-1]:
            raise ValueError(
                f"data coordinates are {data.p_focal.shape[-1]}D but the kernel "
                f"is {self.p_support.shape[-1]}D")
        return self.calculate_total_score(
            data.x_focal, data.p_focal, data.x_neighbor, data.p_neighbor,
            data.edge_attr_neighbor, is_last_layer)


class KernelSetConv(Module):

    def __init__(self, L1, L2, L3, L4, D, node_attr_dim, edge_attr_dim):
        super().__init__()
        self.L = [L1, L2, L3, L4]
        self.kernelconvs = ModuleList([
            KernelConv(L=L1, D=D, num_supports=1, node_attr_dim=node_attr_dim,
                       edge_attr_dim=edge_attr_dim),
            KernelConv(L=L2, D=D, num_supports=2, node_attr_dim=node_attr_dim,
                       edge_attr_dim=edge_attr_dim),
            KernelConv(L=L3, D=D, num_supports=3, node_attr_dim=node_attr_dim,
                       edge_attr_dim=edge_attr_dim),
            KernelConv(L=L4, D=D, num_supports=4, node_attr_dim=node_attr_dim,
                       edge_attr_dim=edge_attr_dim),
        ])
        self.num_kernel_list = list(self.L)

    def get_num_kernel(self):
        return sum(self.L)

    def forward(self, is_last_layer, data):
        x, p = data.x, data.p

        index_list = []
        zeros = torch.zeros(sum(self.num_kernel_list), x.shape[0], device=p.device)
        start_row_id = 0
        start_col_id = 0

        for deg in range(1, 5):
            selected_index = data[f"selected_index_deg{deg}"]
            x_focal = torch.index_select(x, 0, selected_index)
            num_focal = x_focal.shape[0]

            if num_focal != 0:
                x_neighbor = torch.index_select(x, 0, data[f"nei_index_deg{deg}"])
                x_neighbor = x_neighbor.reshape(-1, deg, x_neighbor.shape[-1])

                sc = self.kernelconvs[deg - 1](
                    is_last_layer=is_last_layer,
                    data=Data(x_focal=x_focal,
                              p_focal=data[f"p_focal_deg{deg}"],
                              x_neighbor=x_neighbor,
                              p_neighbor=data[f"nei_p_deg{deg}"],
                              edge_attr_neighbor=data[f"nei_edge_attr_deg{deg}"]),
                )

                zeros[start_row_id:start_row_id + self.num_kernel_list[deg - 1],
                      start_col_id:start_col_id + num_focal] = sc

                index_list.append(selected_index)
                start_row_id += self.num_kernel_list[deg - 1]
                start_col_id += num_focal
            else:
                start_row_id += self.num_kernel_list[deg - 1]


        sc = zeros[:, torch.sort(torch.cat(index_list), dim=0)[1]].T
        return sc


class MolGCN(MessagePassing):

    def __init__(self, num_layers, num_kernel1_1hop, num_kernel2_1hop,
                 num_kernel3_1hop, num_kernel4_1hop, num_kernel1_Nhop,
                 num_kernel2_Nhop, num_kernel3_Nhop, num_kernel4_Nhop,
                 x_dim, p_dim, edge_attr_dim):
        super().__init__(aggr="add")
        if num_layers < 1:
            raise ValueError("at least one convolution layer is needed")
        self.num_layers = num_layers

        self.layers = ModuleList()
        self.num_kernels_list = []

        first = KernelSetConv(num_kernel1_1hop, num_kernel2_1hop,
                              num_kernel3_1hop, num_kernel4_1hop,
                              D=p_dim, node_attr_dim=x_dim,
                              edge_attr_dim=edge_attr_dim)
        self.layers.append(first)
        self.num_kernels_list.append(
            num_kernel1_1hop + num_kernel2_1hop + num_kernel3_1hop + num_kernel4_1hop)

        for _ in range(num_layers - 1):
            layer = KernelSetConv(num_kernel1_Nhop, num_kernel2_Nhop,
                                  num_kernel3_Nhop, num_kernel4_Nhop,
                                  D=p_dim, node_attr_dim=self.num_kernels_list[-1],
                                  edge_attr_dim=edge_attr_dim)
            self.layers.append(layer)
            self.num_kernels_list.append(layer.get_num_kernel())

    def num_kernels(self, layer):
        return self.num_kernels_list[layer]

    def forward(self, x, edge_index, p, data):
        h = x
        original_x = data.x
        try:
            for i in range(self.num_layers):
                data.x = h
                sim_sc = self.layers[i](is_last_layer=(i == self.num_layers - 1),
                                        data=data)
                h = self.propagate(edge_index=edge_index, sim_sc=sim_sc)
        finally:
            data.x = original_x
        return h

    def message(self, sim_sc_j):
        return sim_sc_j


class MolKGNNNet(Module):

    def __init__(self, num_layers=4, num_kernel1_1hop=10, num_kernel2_1hop=20,
                 num_kernel3_1hop=30, num_kernel4_1hop=50, num_kernel1_Nhop=10,
                 num_kernel2_Nhop=20, num_kernel3_Nhop=30, num_kernel4_Nhop=50,
                 x_dim=MOLKG_NODE_DIM, p_dim=MOLKG_POS_DIM,
                 edge_attr_dim=MOLKG_EDGE_DIM, drop_ratio=0.0,
                 graph_embedding_dim=32):
        super().__init__()
        self.num_layers = num_layers
        self.node_batch_norm = BatchNorm1d(x_dim)
        self.edge_batch_norm = BatchNorm1d(edge_attr_dim)

        nhop_total = (num_kernel1_Nhop + num_kernel2_Nhop
                      + num_kernel3_Nhop + num_kernel4_Nhop)
        self.graph_embedding_lin1 = Linear(nhop_total, graph_embedding_dim)
        self.graph_embedding_lin2 = Linear(graph_embedding_dim, graph_embedding_dim)
        self.dropout = Dropout(drop_ratio)
        self.act = swish
        self.pool = global_add_pool

        self.gnn = MolGCN(num_layers=num_layers,
                          num_kernel1_1hop=num_kernel1_1hop,
                          num_kernel2_1hop=num_kernel2_1hop,
                          num_kernel3_1hop=num_kernel3_1hop,
                          num_kernel4_1hop=num_kernel4_1hop,
                          num_kernel1_Nhop=num_kernel1_Nhop,
                          num_kernel2_Nhop=num_kernel2_Nhop,
                          num_kernel3_Nhop=num_kernel3_Nhop,
                          num_kernel4_Nhop=num_kernel4_Nhop,
                          x_dim=x_dim, p_dim=p_dim, edge_attr_dim=edge_attr_dim)

    def forward(self, data):
        x = self.node_batch_norm(data.x)
        edge_attr = self.edge_batch_norm(data.edge_attr)

        node_representation = self.gnn(x=x, edge_index=data.edge_index,
                                       p=data.p, data=data)
        graph_representation = self.pool(
            self.graph_embedding_lin2(self.dropout(self.act(
                self.graph_embedding_lin1(node_representation)))),
            data.batch)
        return graph_representation


class MolKGNNWithHead(Module):

    def __init__(self, n_tasks: int, graph_embedding_dim: int, **net_kwargs):
        super().__init__()
        self.net = MolKGNNNet(graph_embedding_dim=graph_embedding_dim, **net_kwargs)
        self.head = Linear(graph_embedding_dim, n_tasks)

    def forward(self, batch) -> torch.Tensor:
        out = self.net(batch)
        return self.head(out).view(out.shape[0], -1)


class MolKGNNEncoder(TorchEncoder):

    stereo_sensitive = True

    def __init__(self, n_tasks: int, num_layers: int = 4,
                 num_kernel1_1hop: int = 10, num_kernel2_1hop: int = 20,
                 num_kernel3_1hop: int = 30, num_kernel4_1hop: int = 50,
                 num_kernel1_Nhop: int = 10, num_kernel2_Nhop: int = 20,
                 num_kernel3_Nhop: int = 30, num_kernel4_Nhop: int = 50,
                 graph_embedding_dim: int = 32, dropout: float = 0.0,
                 seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.n_tasks = n_tasks
        self._receptive_fields = ReceptiveFieldsForDegree()
        self.module = MolKGNNWithHead(
            n_tasks=n_tasks, graph_embedding_dim=graph_embedding_dim,
            num_layers=num_layers,
            num_kernel1_1hop=num_kernel1_1hop, num_kernel2_1hop=num_kernel2_1hop,
            num_kernel3_1hop=num_kernel3_1hop, num_kernel4_1hop=num_kernel4_1hop,
            num_kernel1_Nhop=num_kernel1_Nhop, num_kernel2_Nhop=num_kernel2_Nhop,
            num_kernel3_Nhop=num_kernel3_Nhop, num_kernel4_Nhop=num_kernel4_Nhop,
            x_dim=MOLKG_NODE_DIM, p_dim=MOLKG_POS_DIM,
            edge_attr_dim=MOLKG_EDGE_DIM, drop_ratio=dropout,
        )

    def featurize(self, smiles: str) -> Optional[Any]:
        data = smiles_to_data(smiles)
        if data is None or data.x is None or data.x.shape[0] == 0:
            return None
        return self._receptive_fields(data)

    def collate(self, items: Sequence[Any]) -> Any:
        from torch_geometric.data import Batch

        return Batch.from_data_list(list(items))

    def forward(self, batch: Any) -> torch.Tensor:
        return self.module(batch)

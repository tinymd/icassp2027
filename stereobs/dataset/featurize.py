"""Prepare encoder features and manage versioned, SMILES-keyed feature caches.

Owns fingerprint/graph/3D feature factories and the encoder-to-store mapping."""

import os
import pickle
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
from rdkit import Chem

from .. import config


class FeatureStore:
    """Cache one encoder's features and failed SMILES; save only when requested."""

    def __init__(
        self,
        name: str,
        featurize_one: Callable[[str], Optional[object]],
        version: int = 1,
    ):
        self.name = name
        self.version = version
        self._fn = featurize_one
        self._mem: Dict[str, object] = {}
        self.failures: Set[str] = set()
        self._dirty = 0

    @property
    def path(self) -> str:
        return os.path.join(config.CACHE, "features", f"{self.name}-v{self.version}.pkl")

    @property
    def featurize_one(self) -> Callable[[str], Optional[object]]:
        return self._fn

    def load(self) -> "FeatureStore":
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                blob = pickle.load(f)
            self._mem = blob["features"]
            self.failures = blob.get("failures", set())
        return self

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump({"features": self._mem, "failures": self.failures}, f,
                            protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._dirty = 0

    def __contains__(self, smiles: str) -> bool:
        return smiles in self._mem

    def get(self, smiles: str) -> Optional[object]:
        if smiles in self._mem:
            return self._mem[smiles]
        if smiles in self.failures:
            return None
        try:
            feat = self._fn(smiles)
        except Exception:
            feat = None
        if feat is None:
            self.failures.add(smiles)
            return None
        self._mem[smiles] = feat
        self._dirty += 1
        return feat

    def put(self, smiles: str, feat: Optional[object]) -> None:
        if feat is None:
            self.failures.add(smiles)
            return
        self._mem[smiles] = feat
        self._dirty += 1

    def warm(
        self,
        smiles_list: Iterable[str],
        progress_every: int = 500,
        save_every: int = 2000,
        label: str = "",
    ) -> Dict[str, int]:
        todo = [s for s in dict.fromkeys(smiles_list)
                if s not in self._mem and s not in self.failures]
        n_fail_before = len(self.failures)
        for i, smi in enumerate(todo, 1):
            self.get(smi)
            if progress_every and i % progress_every == 0:
                print(f"  [{self.name}{label}] {i}/{len(todo)} "
                      f"({len(self.failures) - n_fail_before} failed)", flush=True)
            if save_every and self._dirty >= save_every:
                self.save()
        if self._dirty:
            self.save()
        return {
            "requested": len(todo),
            "cached": len(self._mem),
            "failed": len(self.failures) - n_fail_before,
        }

    def batch(self, smiles_list: Sequence[str]) -> List[Optional[object]]:
        return [self.get(s) for s in smiles_list]


def fingerprint_store(use_chirality: bool, n_bits: int = 2048, radius: int = 2) -> FeatureStore:
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality
    )

    def one(smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return np.frombuffer(
            gen.GetFingerprintAsNumPy(mol).astype(np.uint8).tobytes(), dtype=np.uint8
        ).copy()

    return FeatureStore(f"morgan{'-chiral' if use_chirality else ''}-r{radius}-{n_bits}", one)

_E_STEREO = {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS}
_Z_STEREO = {Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS}


def assign_cip_labels(mol) -> List[Optional[str]]:
    from rdkit.Chem import rdCIPLabeler

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    rdCIPLabeler.AssignCIPLabels(mol)
    return [a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else None
            for a in mol.GetAtoms()]


def _stereo_featurizer_class():
    from openpom.feat.graph_featurizer import GraphData, GraphFeaturizer

    class StereoGraphFeaturizer(GraphFeaturizer):
        N_ATOM_STEREO = 3
        N_BOND_STEREO = 3

        def _featurize(self, datapoint, **kwargs):
            graph = super()._featurize(datapoint, **kwargs)
            if not isinstance(datapoint, Chem.rdchem.Mol):
                raise ValueError(
                    "Feature field should contain smiles for featurizer!"
                )
            if self.is_adding_hs:
                datapoint = Chem.AddHs(datapoint)

            a_extra = np.zeros(
                (datapoint.GetNumAtoms(), self.N_ATOM_STEREO), dtype=float
            )
            for i, label in enumerate(assign_cip_labels(datapoint)):
                if label == "R":
                    a_extra[i, 0] = 1.0
                elif label == "S":
                    a_extra[i, 1] = 1.0
                else:
                    a_extra[i, 2] = 1.0

            b_extra: List[List[bool]] = []
            for bond in datapoint.GetBonds():
                stereo = bond.GetStereo()
                is_e, is_z = stereo in _E_STEREO, stereo in _Z_STEREO
                b_extra.extend(2 * [[is_e, is_z, not (is_e or is_z)]])

            return GraphData(
                node_features=np.hstack([graph.node_features, a_extra]),
                edge_index=graph.edge_index,
                edge_features=np.hstack([
                    graph.edge_features,
                    np.asarray(b_extra, dtype=float).reshape(
                        -1, self.N_BOND_STEREO
                    ),
                ]),
            )

    return StereoGraphFeaturizer

GRAPH_FEATURE_DIMS = {False: (134, 6), True: (137, 9)}


def graph_featurizer(stereo: bool = False):
    if stereo:
        return _stereo_featurizer_class()()
    from openpom.feat.graph_featurizer import GraphFeaturizer

    return GraphFeaturizer()


def mpnnpom_store(stereo: bool = False) -> FeatureStore:
    feat = graph_featurizer(stereo=stereo)
    name = "openpom-graph-stereo" if stereo else "openpom-graph"

    def one(smiles: str):
        out = feat.featurize([smiles])
        if len(out) == 0 or not hasattr(out[0], "node_features"):
            return None
        return out[0]

    return FeatureStore(name, one)

CHIENN_FEATURE_DIMS = {False: (43, 7), True: (43, 10)}


def chienn_edge_node_dim(ez: bool) -> int:
    atom, bond = CHIENN_FEATURE_DIMS[ez]
    return 2 * atom + bond


def bond_ez_block(mol, edge_index) -> np.ndarray:
    n = edge_index.shape[1] // 2
    out = np.zeros((n * 2, 3), dtype=np.float32)
    for i in range(n):
        a, b = int(edge_index[0, 2 * i]), int(edge_index[1, 2 * i])
        bond = mol.GetBondBetweenAtoms(a, b)
        stereo = bond.GetStereo() if bond is not None else None
        is_e, is_z = stereo in _E_STEREO, stereo in _Z_STEREO
        out[2 * i:2 * i + 2] = [float(is_e), float(is_z), float(not (is_e or is_z))]
    return out


def chienn_featurize_one(smiles: str, ez: bool = False):
    import sys

    if config.CHIENN_REPO not in sys.path:
        sys.path.insert(0, config.CHIENN_REPO)

    if not ez:
        from chienn.data.featurize import smiles_to_data_with_circle_index

        return smiles_to_data_with_circle_index(smiles)

    import torch

    from chienn.data.edge_graph.to_edge_graph import to_edge_graph
    from chienn.data.featurization.mol_to_data import mol_to_data
    from chienn.data.featurization.smiles_to_3d_mol import smiles_to_3d_mol

    mol = smiles_to_3d_mol(smiles)
    if mol is None:
        return None
    data = mol_to_data(mol)
    data.edge_attr = torch.as_tensor(np.hstack(
        [data.edge_attr.numpy(), bond_ez_block(mol, data.edge_index)]))
    data = to_edge_graph(data)
    data.pos = None
    return data


def chienn_store(ez: bool = False) -> FeatureStore:
    name = "chienn-edgegraph-ez" if ez else "chienn-edgegraph"

    def one(smiles: str):
        data = chienn_featurize_one(smiles, ez=ez)
        if data is None or data.x is None or data.x.shape[0] == 0:
            return None
        return data

    return FeatureStore(name, one)


def molkg_store() -> FeatureStore:
    from ..encoders.molkg import MolKGNNEncoder

    encoder = MolKGNNEncoder(n_tasks=1)

    def one(smiles: str):
        return encoder.featurize(smiles)

    return FeatureStore("molkg-receptive-field", one)


def moleculeformer_store() -> FeatureStore:
    from ..encoders.moleculeformer import MoleculeFormerEncoder

    encoder = MoleculeFormerEncoder(n_tasks=1)

    def one(smiles: str):
        return encoder.featurize(smiles)

    return FeatureStore("moleculeformer-3d-fp", one)

STORES: Dict[str, Callable[[], FeatureStore]] = {
    "morgan": lambda: fingerprint_store(use_chirality=False),
    "morgan-chiral": lambda: fingerprint_store(use_chirality=True, radius=3),
    "mpnnpom": mpnnpom_store,
    "mpnnpom-stereo": lambda: mpnnpom_store(stereo=True),
    "dmpnn": mpnnpom_store,
    "dmpnn-stereo": lambda: mpnnpom_store(stereo=True),
    "chienn": chienn_store,
    "chienn-ez": lambda: chienn_store(ez=True),
    "molkg": molkg_store,
    "moleculeformer": moleculeformer_store,
}


def get_store(kind: str, load: bool = True) -> FeatureStore:
    """Construct a named feature store and optionally load its existing cache."""
    if kind not in STORES:
        raise KeyError(f"unknown feature kind {kind!r}; known: {sorted(STORES)}")
    store = STORES[kind]()
    return store.load() if load else store

ENCODER_STORE = {
    "morgan_rf": "morgan-chiral", "morgan_rf_em": "morgan-chiral",
    "morgan_rf_blind": "morgan", "openpom_mpnnpom": "mpnnpom",
    "openpom_mpnnpom_stereo": "mpnnpom-stereo", "chienn": "chienn",
    "molkg": "molkg", "moleculeformer": "moleculeformer",
    "dmpnn": "mpnnpom", "dmpnn_stereo": "mpnnpom-stereo", "chienn_ez": "chienn-ez",
}

# Preserve the coverage intersection used by archived result records.
COMMON_COVERAGE_STORES = (
    "morgan-chiral", "morgan", "mpnnpom", "mpnnpom-stereo",
    "chienn", "molkg", "moleculeformer",
)


def encoder_store(encoder_name: str) -> str:
    """Return the versioned feature-store key for an encoder recipe."""
    return ENCODER_STORE[encoder_name]

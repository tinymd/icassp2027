"""Locate BACE/odor_val200 assets and load aligned labels and versioned indices."""

import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .candidates import CANDIDATE_INDEX_VERSION, CandidateSet, load_index

from ..config import ROOT

DATA_DIR = os.path.join(ROOT, "data")

CLASS_INDEX_NAME = "stereo_class_index.pkl"
GROUPS_NAME = "stereoisomer_groups.pkl"
TABLE_NAME = "stereo_index_table.csv"
STATS_NAME = "stereo_stats.json"

CANDIDATES_NAME = f"candidates-v{CANDIDATE_INDEX_VERSION}.pkl"


@dataclass(frozen=True)
class DatasetSpec:
    """Describe raw labels and the row-aligned stereo/candidate artifacts for a domain."""

    key: str
    raw_file: str
    smiles_col: str
    task_type: str
    label_cols: List[str] = field(default_factory=list)
    drop_cols: List[str] = field(default_factory=list)
    note: str = ""

    @property
    def dir(self) -> str:
        return os.path.join(DATA_DIR, self.key)

    @property
    def raw_path(self) -> str:
        return os.path.join(self.dir, "raw", self.raw_file)

    @property
    def index_dir(self) -> str:
        return os.path.join(self.dir, "index")

    @property
    def class_index_path(self) -> str:
        return os.path.join(self.index_dir, CLASS_INDEX_NAME)

    @property
    def groups_path(self) -> str:
        return os.path.join(self.index_dir, GROUPS_NAME)

    @property
    def table_path(self) -> str:
        return os.path.join(self.index_dir, TABLE_NAME)

    @property
    def candidates_path(self) -> str:
        return os.path.join(self.index_dir, CANDIDATES_NAME)

    @property
    def stats_path(self) -> str:
        return os.path.join(self.index_dir, STATS_NAME)

    def load_raw(self, aligned: bool = True) -> pd.DataFrame:
        df = pd.read_csv(self.raw_path)
        if not aligned or not os.path.exists(self.table_path):
            return df
        keep = pd.read_csv(self.table_path, usecols=["source_row"])["source_row"]
        if len(keep) == len(df):
            return df
        return df.iloc[keep.tolist()].reset_index(drop=True)

    def label_columns(self, df: Optional[pd.DataFrame] = None) -> List[str]:
        if self.label_cols:
            return list(self.label_cols)
        if df is None:
            df = self.load_raw()
        drop = {self.smiles_col, *self.drop_cols}
        return [c for c in df.columns if c not in drop]

    def load_class_index(self) -> dict:
        with open(self.class_index_path, "rb") as f:
            return pickle.load(f)

    def load_groups(self) -> dict:
        with open(self.groups_path, "rb") as f:
            return pickle.load(f)

    def load_candidates(
        self, smiles: Optional[Sequence[str]] = None
    ) -> Dict[str, CandidateSet]:
        index = load_index(self.candidates_path, self.key)
        if smiles is not None:
            missing = [s for s in dict.fromkeys(smiles) if s not in index]
            if missing:
                raise KeyError(
                    f"{self.key}: candidate index covers "
                    f"{len(set(smiles)) - len(missing)}/{len(set(smiles))} recorded "
                    f"SMILES; missing e.g. {missing[:3]!r}. Rebuild with: "
                    f"python -m stereobs.dataset.build_index --dataset {self.key}"
                )
        return index

DATASETS = {
    "odor_val200": DatasetSpec(
        key="odor_val200",
        raw_file="curated_GS_LF_merged_5707_stereo_min200pos.csv",
        smiles_col="IsomericSMILES", task_type="multilabel",
        drop_cols=["descriptors"],
        note="5,463 molecules; 32 descriptors with >200 positives in the 5,707-row source corpus.",
    ),
    "bace": DatasetSpec(
        key="bace", raw_file="bace.csv", smiles_col="mol",
        task_type="binary", label_cols=["Class"],
        note="1,513 MoleculeNet BACE-1 inhibitors; binary activity only.",
    ),
}


def get(key: str) -> DatasetSpec:
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {key!r}; known: {sorted(DATASETS)}")
    return DATASETS[key]

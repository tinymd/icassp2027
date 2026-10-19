"""Classify stereogenic elements and group fully specified stereoisomers by skeleton."""

from collections import defaultdict
from typing import Dict, Iterable, List, NamedTuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

CLASSES = ("achiral", "specified", "unspecified")


class StereoProfile(NamedTuple):
    n_elements: int
    n_unspecified: int
    n_tetrahedral: int
    n_unspecified_tetrahedral: int
    flat_smiles: str
    stereo_class: str
    canonical_smiles: str


def stereo_profile(smiles: str) -> StereoProfile:
    """Count all potential R/S and E/Z elements and classify their specification state."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")

    n_all = n_unspec_all = n_tet = n_unspec_tet = 0
    for element in Chem.FindPotentialStereo(mol):
        unspecified = str(element.specified) != "Specified"
        n_all += 1
        n_unspec_all += unspecified
        if str(element.type) == "Atom_Tetrahedral":
            n_tet += 1
            n_unspec_tet += unspecified

    canonical = Chem.MolToSmiles(mol, canonical=True)
    Chem.RemoveStereochemistry(mol)
    flat = Chem.MolToSmiles(mol, canonical=True)
    return StereoProfile(
        n_all, n_unspec_all, n_tet, n_unspec_tet, flat,
        classify(n_all, n_unspec_all), canonical,
    )


def classify(n_elements: int, n_unspecified: int) -> str:
    if n_elements == 0:
        return "achiral"
    return "unspecified" if n_unspecified > 0 else "specified"


def build_class_index(classes: Iterable[str]) -> Dict[str, List[int]]:
    index = {c: [] for c in CLASSES}
    for i, label in enumerate(classes):
        index[label].append(i)
    return index


def build_groups(profiles: Iterable[StereoProfile]) -> Dict[str, List[int]]:
    buckets = defaultdict(list)
    seen = defaultdict(set)
    for i, prof in enumerate(profiles):
        if prof.stereo_class != "specified":
            continue
        if prof.canonical_smiles in seen[prof.flat_smiles]:
            continue
        seen[prof.flat_smiles].add(prof.canonical_smiles)
        buckets[prof.flat_smiles].append(i)
    return {flat: idxs for flat, idxs in buckets.items() if len(idxs) >= 2}

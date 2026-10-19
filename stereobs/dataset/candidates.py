"""Enumerate admissible configurations and persist geometry-filtered candidate sets.

Keeps the CandidateSet pickle location and loads legacy data.candidates artifacts."""

import multiprocessing as mp
import os
import pickle
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)

from ..config import SEED
from .stereo import stereo_profile

RDLogger.DisableLog("rdApp.*")

K_EXACT = 3

N_SAMPLES = 8

MAX_ENUMERATE = 1024

REQUIRE_EMBEDDABLE = True

CANDIDATE_INDEX_VERSION = 3


@dataclass(frozen=True)
class CandidateSet:
    """Enumerated configurations and completeness/geometry metadata for one SMILES."""

    smiles: str
    candidates: Tuple[str, ...]
    k: int
    exact: bool
    n_invalid: int = 0
    geometry_verified: bool = True

    def __len__(self) -> int:
        return len(self.candidates)

    @property
    def is_ambiguous(self) -> bool:
        return len(self.candidates) > 1

    @property
    def is_resolved(self) -> bool:
        return len(self.candidates) == 1 and self.exact and self.geometry_verified

    @property
    def uniform_weights(self) -> List[float]:
        n = len(self.candidates)
        return [1.0 / n] * n


def enumerate_candidates(
    smiles: str,
    k_exact: int = K_EXACT,
    n_samples: int = N_SAMPLES,
    seed: int = SEED,
    require_embeddable: bool = REQUIRE_EMBEDDABLE,
) -> CandidateSet:
    """Resolve only unspecified elements, enumerating small sets and sampling large ones."""
    try:
        prof = stereo_profile(smiles)
    except ValueError:
        return CandidateSet(smiles, (smiles,), 0, False, 0, geometry_verified=False)

    k = prof.n_unspecified
    if k == 0:
        return CandidateSet(smiles, (prof.canonical_smiles,), 0, True)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return CandidateSet(smiles, (smiles,), 0, False, 0, geometry_verified=False)

    exact = k <= k_exact
    cap = min(2 ** k, MAX_ENUMERATE) if exact else n_samples
    opts = StereoEnumerationOptions(
        onlyUnassigned=True,
        unique=True,
        maxIsomers=cap,
        rand=seed,
    )
    try:
        out = [Chem.MolToSmiles(m) for m in EnumerateStereoisomers(mol, opts)]
    except Exception:
        out = []

    geometry_verified = True
    n_invalid = 0
    if require_embeddable and out:
        f_opts = StereoEnumerationOptions(
            onlyUnassigned=True, unique=True, maxIsomers=cap, rand=seed,
            tryEmbedding=True,
        )
        try:
            kept = [Chem.MolToSmiles(m) for m in EnumerateStereoisomers(mol, f_opts)]
        except Exception:
            kept = out
        if kept:
            n_invalid = len(out) - len(kept)
            out = kept
        else:
            n_invalid = len(out)
            geometry_verified = False

    if not out:
        return CandidateSet(
            smiles, (Chem.MolToSmiles(mol),), k, False, n_invalid,
            geometry_verified=False,
        )

    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)

    complete = exact and (2 ** k <= MAX_ENUMERATE)
    return CandidateSet(smiles, tuple(uniq), k, complete, n_invalid, geometry_verified)


def _init_worker() -> None:
    RDLogger.DisableLog("rdApp.*")


def _enumerate_one(smiles: str) -> Tuple[str, CandidateSet]:
    return smiles, enumerate_candidates(smiles)


def table_smiles(spec) -> List[str]:
    table = pd.read_csv(spec.table_path)
    return [str(s) for s in table["smiles"].values]


class _IndexUnpickler(pickle.Unpickler):
    """Read original candidate pickles without recreating the retired data package."""


    def find_class(self, module, name):
        if module == "data.candidates" and name == "CandidateSet":
            return CandidateSet
        return super().find_class(module, name)


def load_candidate_payload(path: str) -> dict:
    """Load an index or corruption payload containing current or legacy CandidateSet objects."""
    with open(path, "rb") as f:
        return _IndexUnpickler(f).load()


def load_index(path: str, domain: str) -> Dict[str, CandidateSet]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no candidate index at {path}\n"
            f"  build it with: python -m stereobs.dataset.build_index --dataset {domain}"
        )
    payload = load_candidate_payload(path)
    got = payload.get("version")
    if got != CANDIDATE_INDEX_VERSION:
        raise ValueError(
            f"candidate index {path} is v{got}, this code reads "
            f"v{CANDIDATE_INDEX_VERSION}; rebuild with "
            f"python -m stereobs.dataset.build_index --dataset {domain}"
        )
    if payload.get("domain") != domain:
        raise ValueError(
            f"candidate index {path} was built for {payload.get('domain')!r}, "
            f"asked for {domain!r}"
        )
    return payload["index"]


def save_index(path: str, domain: str, index: Dict[str, CandidateSet]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "version": CANDIDATE_INDEX_VERSION,
        "domain": domain,
        "rules": {
            "k_exact": K_EXACT,
            "n_samples": N_SAMPLES,
            "max_enumerate": MAX_ENUMERATE,
            "require_embeddable": REQUIRE_EMBEDDABLE,
            "seed": SEED,
        },
        "index": index,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def build_candidate_index(
    spec,
    smiles: Optional[Sequence[str]] = None,
    workers: int = 1,
    chunksize: int = 4,
    verbose: bool = True,
) -> Dict[str, CandidateSet]:
    path = spec.candidates_path
    domain = spec.key
    index: Dict[str, CandidateSet] = {}
    if os.path.exists(path):
        index = load_index(path, domain)
        if verbose:
            print(f"{domain}: {len(index)} already indexed", flush=True)

    source = table_smiles(spec) if smiles is None else [str(s) for s in smiles]
    todo = [s for s in dict.fromkeys(source) if s not in index]
    if not todo:
        if verbose:
            print(f"{domain}: nothing to do", flush=True)
        return index

    easy, hard = [], []
    for s in todo:
        try:
            k = stereo_profile(s).n_unspecified
        except ValueError:
            k = 0
        (easy if k == 0 else hard).append(s)
    if verbose:
        print(f"{domain}: {len(easy)} trivial + {len(hard)} needing the filter, "
              f"{workers} workers", flush=True)

    t0 = time.time()
    for s in easy:
        index[s] = enumerate_candidates(s)
    if verbose:
        print(f"  trivial done in {time.time() - t0:.1f}s", flush=True)

    t0, done = time.time(), 0
    if workers > 1:
        with mp.Pool(workers, initializer=_init_worker) as pool:
            for smi, cs in pool.imap_unordered(_enumerate_one, hard, chunksize=chunksize):
                index[smi] = cs
                done += 1
                if verbose and done % 200 == 0:
                    el = time.time() - t0
                    print(f"  {done}/{len(hard)}  {done / el:.1f}/s  "
                          f"eta {(len(hard) - done) / (done / el) / 60:.1f} min",
                          flush=True)
                if done % 1000 == 0:
                    save_index(path, domain, index)
    else:
        for smi in hard:
            index[smi] = enumerate_candidates(smi)
            done += 1
            if verbose and done % 200 == 0:
                print(f"  {done}/{len(hard)}", flush=True)

    save_index(path, domain, index)
    if verbose:
        print(f"{domain}: done in {(time.time() - t0) / 60:.1f} min -> {path}")
    return index


def summarize(index: Dict[str, CandidateSet]) -> Dict[str, float]:
    sizes = [len(c) for c in index.values()]
    amb = [c for c in index.values() if c.is_ambiguous]
    inexact = [c for c in amb if not c.exact]
    ks = [c.k for c in index.values()]
    invalid = [c for c in index.values() if c.n_invalid > 0]
    return {
        "n_molecules": len(index),
        "n_ambiguous": len(amb),
        "n_unambiguous": len(index) - len(amb),
        "n_resolved": sum(1 for c in index.values() if c.is_resolved),
        "n_geometry_unverified": sum(
            1 for c in index.values() if not c.geometry_verified
        ),
        "total_forwards": sum(sizes),
        "mean_forwards": sum(sizes) / max(len(sizes), 1),
        "mean_forwards_ambiguous": sum(len(c) for c in amb) / max(len(amb), 1),
        "n_subsampled": len(inexact),
        "pct_ambiguous_exact": 100.0 * (len(amb) - len(inexact)) / max(len(amb), 1),
        "max_k": max(ks) if ks else 0,
        "n_with_invalid": len(invalid),
        "n_invalid_total": sum(c.n_invalid for c in index.values()),
        "forwards_saved": sum(c.n_invalid for c in index.values()),
    }

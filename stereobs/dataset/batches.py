"""Map molecules to control/SLA candidate sets and collate encoder batches.

Applies configuration-drop selections, label masks, and featurization failure tracking."""

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import Tensor

from .candidates import CandidateSet
from .registry import DATASETS

from .. import config
from . import featurize


@dataclass
class MoleculeRecord:
    row: int
    smiles: str
    candidates: Tuple[str, ...]
    k: int
    exact: bool
    stereo_class: str

    @property
    def is_ambiguous(self) -> bool:
        return len(self.candidates) > 1


def draw_candidate_index(key: str, seed: int, k: int) -> int:
    if k <= 1:
        return 0
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    rng = np.random.RandomState(
        [int(seed) % (2 ** 31), int.from_bytes(digest[:4], "big")]
    )
    return int(rng.randint(k))


def candidates_for(
    smiles: str,
    ambiguity: str,
    index: Dict[str, CandidateSet],
    *,
    seed: Optional[int] = None,
) -> Tuple[Tuple[str, ...], int, bool]:
    cs = index[smiles]
    if ambiguity == "marginal":
        return cs.candidates, cs.k, cs.exact
    if ambiguity == "invent":
        ordered = sorted(cs.candidates)
        if len(ordered) <= 1:
            return (smiles,), cs.k, cs.exact
        s = config.SEED if seed is None else seed
        return (ordered[draw_candidate_index(smiles, s, len(ordered))],), cs.k, cs.exact
    if ambiguity in ("flatten", "mask"):
        return (smiles,), cs.k, cs.exact
    raise ValueError(f"unknown ambiguity mode {ambiguity!r}")


class DomainData:
    """Load aligned labels and supply the candidate set fed to each model recipe."""

    def __init__(
        self,
        domain: str,
        ambiguity: str = "marginal",
        seed: Optional[int] = None,
        corruption: Optional[Any] = None,
    ):
        import pandas as pd

        self.domain = domain
        self.ambiguity = ambiguity

        self.corruption = corruption

        self.seed = config.SEED if seed is None else int(seed)
        spec = DATASETS[domain]
        df = spec.load_raw()
        table = pd.read_csv(spec.table_path)

        cols = spec.label_columns(df)
        y = df[cols].values.astype(np.float32)

        self.label_mask = (~np.isnan(y)).astype(np.float32)
        self.y = np.nan_to_num(y, nan=0.0)
        self.label_columns = cols
        self.n_tasks = len(cols)

        self.smiles = table["smiles"].values.astype(str)
        self.stereo_class = table["stereo_class"].values.astype(str)
        self.n_unspecified = table["n_unspecified"].values.astype(int)

        self.index = spec.load_candidates(self.smiles)

    def fed_smiles(self, row: int) -> str:
        if self.corruption is not None:
            flat = self.corruption.flat_for(int(row))
            if flat is not None:
                return flat
        return self.smiles[row]

    def record(self, row: int) -> MoleculeRecord:
        smi, index = self.smiles[row], self.index
        if self.corruption is not None:
            flat = self.corruption.flat_for(int(row))
            if flat is not None:
                smi, index = flat, self.corruption.index
        cands, k, exact = candidates_for(
            smi, self.ambiguity, index, seed=self.seed
        )
        return MoleculeRecord(
            row=row, smiles=smi, candidates=cands, k=k, exact=exact,
            stereo_class=self.stereo_class[row],
        )

    def records(self, rows: Sequence[int]) -> List[MoleculeRecord]:
        return [self.record(r) for r in rows]

    def all_candidate_smiles(self, rows: Sequence[int]) -> List[str]:
        out: List[str] = []
        for r in rows:
            out.extend(self.record(r).candidates)
        return list(dict.fromkeys(out))


@dataclass
class Batch:
    """Flat encoder inputs with candidate-to-molecule indices, labels, and masks."""

    cand_batch: Any
    segment: Tensor
    slot: Tensor
    cand_mask: Tensor
    y: Tensor
    label_mask: Tensor
    rows: Tensor
    is_ambiguous: Tensor
    n_dropped: int = 0
    dropped_rows: List[int] = field(default_factory=list)

    @property
    def size(self) -> int:
        return int(self.cand_mask.shape[0])

    @property
    def zmax(self) -> int:
        return int(self.cand_mask.shape[1])

    def to(self, device, encoder=None) -> "Batch":
        cb = self.cand_batch
        if encoder is not None:
            cb = encoder.batch_to(cb, device)
        elif hasattr(cb, "to"):
            cb = cb.to(device)
        return Batch(
            cand_batch=cb,
            segment=self.segment.to(device),
            slot=self.slot.to(device),
            cand_mask=self.cand_mask.to(device),
            y=self.y.to(device),
            label_mask=self.label_mask.to(device),
            rows=self.rows.to(device),
            is_ambiguous=self.is_ambiguous.to(device),
            n_dropped=self.n_dropped,
            dropped_rows=self.dropped_rows,
        )


class BatchBuilder:
    """Collate cached candidates and track rows lost to featurization failures."""

    def __init__(
        self,
        data: DomainData,
        encoder,
        store: featurize.FeatureStore,
        masked_rows: Optional[Sequence[int]] = None,
    ):
        self.data = data
        self.encoder = encoder
        self.store = store

        self.masked_rows = set(masked_rows or ())

        self.dropped_rows: Set[int] = set()

    @property
    def n_dropped_total(self) -> int:
        return len(self.dropped_rows)

    def build(self, rows: Sequence[int]) -> Optional[Batch]:
        feats: List[Any] = []
        segment: List[int] = []
        slot: List[int] = []
        kept: List[int] = []
        dropped: List[int] = []

        for r in rows:
            rec = self.data.record(r)
            got = [(s, self.store.get(s)) for s in rec.candidates]
            ok = [(s, f) for s, f in got if f is not None]
            if not ok:
                dropped.append(int(r))
                continue
            b = len(kept)
            kept.append(int(r))
            for j, (_, f) in enumerate(ok):
                feats.append(f)
                segment.append(b)
                slot.append(j)

        if not kept:
            self.dropped_rows.update(dropped)
            return None

        B = len(kept)
        Zmax = max(int(np.bincount(np.asarray(segment), minlength=B).max()), 1)

        cand_mask = torch.zeros((B, Zmax), dtype=torch.bool)
        cand_mask[torch.as_tensor(segment), torch.as_tensor(slot)] = True

        y = torch.from_numpy(self.data.y[kept])
        lm = torch.from_numpy(self.data.label_mask[kept]).clone()
        if self.masked_rows:
            for i, r in enumerate(kept):
                if r in self.masked_rows:
                    lm[i] = 0.0

        self.dropped_rows.update(dropped)

        return Batch(
            cand_batch=self.encoder.collate(feats),
            segment=torch.as_tensor(segment, dtype=torch.long),
            slot=torch.as_tensor(slot, dtype=torch.long),
            cand_mask=cand_mask,
            y=y,
            label_mask=lm,
            rows=torch.as_tensor(kept, dtype=torch.long),
            is_ambiguous=cand_mask.sum(dim=1) > 1,
            n_dropped=len(dropped),
            dropped_rows=dropped,
        )

    def iter_batches(
        self,
        rows: Sequence[int],
        batch_size: int,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ) -> Iterator[Batch]:
        idx = np.asarray(list(rows))
        if shuffle:
            np.random.RandomState(seed).shuffle(idx)
        n = len(idx)
        for start in range(0, n, batch_size):
            chunk = idx[start : start + batch_size]
            if drop_last and len(chunk) < batch_size:
                continue
            b = self.build(chunk.tolist())
            if b is not None:
                yield b

    def warm(self, rows: Sequence[int], label: str = "") -> Dict[str, int]:
        return self.store.warm(self.data.all_candidate_smiles(rows), label=label)


def scatter_candidates(
    flat_logits: Tensor,
    segment: Tensor,
    slot: Tensor,
    B: int,
    Zmax: int,
) -> Tensor:
    T = flat_logits.shape[-1]
    out = flat_logits.new_zeros((B, Zmax, T))
    out[segment, slot] = flat_logits
    return out

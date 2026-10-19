"""Build and validate fixed skeleton-disjoint train/validation/test splits.

Preserves reserved stereoisomer diagnostics and the paper split versions and seeds."""

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .candidates import CANDIDATE_INDEX_VERSION

from .. import config


@dataclass
class Split:
    domain: str
    train: List[int]
    val: List[int]
    test: List[int]
    train_anchor: List[int] = field(default_factory=list)
    train_ambiguous: List[int] = field(default_factory=list)
    diagnostic_groups: Dict[str, List[int]] = field(default_factory=dict)
    probe_masked: List[int] = field(default_factory=list)

    seed: int = config.SPLIT_SEED

    def counts(self) -> Dict[str, int]:
        return {
            "train": len(self.train),
            "train_anchor": len(self.train_anchor),
            "train_ambiguous": len(self.train_ambiguous),
            "val": len(self.val),
            "test": len(self.test),
            "diagnostic_groups": len(self.diagnostic_groups),
            "diagnostic_molecules": sum(len(v) for v in self.diagnostic_groups.values()),
            "probe_masked": len(self.probe_masked),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "domain": self.domain,
                    "seed": self.seed,
                    "train": self.train,
                    "val": self.val,
                    "test": self.test,
                    "train_anchor": self.train_anchor,
                    "train_ambiguous": self.train_ambiguous,
                    "diagnostic_groups": self.diagnostic_groups,
                    "probe_masked": self.probe_masked,
                },
                f,
            )

    @classmethod
    def load(cls, path: str) -> "Split":
        with open(path) as f:
            d = json.load(f)
        return cls(
            domain=d["domain"], train=d["train"], val=d["val"], test=d["test"],
            train_anchor=d["train_anchor"], train_ambiguous=d["train_ambiguous"],
            diagnostic_groups=d["diagnostic_groups"],
            probe_masked=d.get("probe_masked", []), seed=d["seed"],
        )


def _greedy_stratified_groups(
    groups: Sequence[Tuple[str, List[int]]],
    labels: np.ndarray,
    fracs: Dict[str, float],
    rng: np.random.RandomState,
) -> Dict[str, List[str]]:
    names = list(fracs)
    by_name = dict(groups)
    unplaced: Set[str] = set(by_name)

    pos = {g: labels[rows].sum(axis=0) for g, rows in groups}
    size = {g: float(len(rows)) for g, rows in groups}

    n_total = sum(size.values())
    capacity = {s: fracs[s] * n_total for s in names}
    demand = {s: fracs[s] * labels[[i for _, r in groups for i in r]].sum(axis=0)
              for s in names}

    delivered = {s: np.zeros(labels.shape[1]) for s in names}

    out: Dict[str, List[str]] = {s: [] for s in names}

    def place(g: str, s: str) -> None:
        out[s].append(g)
        unplaced.discard(g)
        demand[s] = demand[s] - pos[g]
        delivered[s] = delivered[s] + pos[g]
        capacity[s] -= size[g]

    while unplaced:
        remaining = np.sum([pos[g] for g in unplaced], axis=0)
        candidates = np.flatnonzero(remaining > 0)
        if candidates.size == 0:
            break
        j = int(candidates[np.argmin(remaining[candidates])])
        carriers = sorted(g for g in unplaced if pos[g][j] > 0)

        carriers.sort(key=lambda g: (-pos[g][j], g))
        g = carriers[0]

        room = [s for s in names
                if capacity[s] > 0 or delivered[s][j] == 0] or names
        best = max(room, key=lambda s: (demand[s][j], capacity[s], rng.rand()))
        place(g, best)

    leftover = sorted(unplaced)
    rng.shuffle(leftover)
    for g in leftover:
        best = max(names, key=lambda s: (capacity[s], rng.rand()))
        place(g, best)
    return out


def build_split(
    domain: str,
    seed: int = config.SPLIT_SEED,
    test_frac: Optional[float] = None,
    val_frac: Optional[float] = None,
    mask_probe_labels: bool = False,
) -> Split:
    from .registry import DATASETS

    if test_frac is None:
        override = config.SPLIT_TEST_FRAC.get(domain)
        test_frac = config.TEST_FRAC if override is None else override
    if val_frac is None:
        override = config.SPLIT_VAL_FRAC.get(domain)
        val_frac = config.VAL_FRAC if override is None else override

    spec = DATASETS[domain]
    df = spec.load_raw()
    table = pd.read_csv(spec.table_path)
    labels = df[spec.label_columns(df)].values.astype(float)
    labels = np.nan_to_num(labels, nan=0.0)

    index = spec.load_candidates([str(s) for s in table["smiles"].values])
    unambiguous = np.array(
        [index[str(s)].is_resolved for s in table["smiles"].values], dtype=bool
    )
    skeleton = table["flat_smiles"].values

    annotated = np.array(
        [c != "unspecified" for c in table["stereo_class"].values], dtype=bool
    )
    evaluable = unambiguous & annotated

    rows_by_skeleton: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(skeleton):
        rows_by_skeleton[s].append(i)

    clean_skeletons, dirty_skeletons = [], []
    for s, rows in rows_by_skeleton.items():
        (clean_skeletons if all(evaluable[i] for i in rows) else dirty_skeletons).append(s)

    rng = np.random.RandomState(seed)

    groups = spec.load_groups()
    reachable = sorted(
        s for s in clean_skeletons if s in groups and len(groups[s]) >= 2
    )
    n_keep = (
        len(reachable)
        if len(reachable) <= 2 * config.MIN_DIAGNOSTIC_GROUPS
        else len(reachable) // 2
    )
    order = rng.permutation(len(reachable))
    forced_test = sorted(reachable[i] for i in order[:n_keep])
    forced_rows = sorted({i for s in forced_test for i in rows_by_skeleton[s]})

    cls = table["stereo_class"].values
    is_achiral = cls == "achiral"
    in_pool = cls != "unspecified"
    n_clean = sum(len(rows_by_skeleton[s]) for s in clean_skeletons)
    p_achiral = float((is_achiral & in_pool).sum()) / max(int(in_pool.sum()), 1)

    def stratum_of(s: str) -> str:
        rows = rows_by_skeleton[s]
        flags = {bool(is_achiral[i]) for i in rows}
        assert len(flags) == 1, f"skeleton {s} mixes achiral and specified rows"
        return "achiral" if flags.pop() else "specified"

    target = config.SPLIT_TARGET_ACHIRAL.get(domain)
    p_used = p_achiral if target is None else float(target)
    n_test = int(round(test_frac * n_clean))
    n_val = int(round(val_frac * n_clean))
    n_test_ach = int(round(p_used * n_test))
    n_val_ach = int(round(p_used * n_val))
    quota = {
        "achiral": {"test": n_test_ach, "val": n_val_ach},
        "specified": {"test": n_test - n_test_ach, "val": n_val - n_val_ach},
    }

    assigned: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for name in ("achiral", "specified"):
        eligible = [s for s in clean_skeletons
                    if s not in set(forced_test) and stratum_of(s) == name]
        forced_here = sum(
            1 for s in forced_test if stratum_of(s) == name
            for _ in rows_by_skeleton[s]
        )
        n_here = sum(len(rows_by_skeleton[s]) for s in eligible)
        if not n_here:
            continue
        test_left = max(quota[name]["test"] - forced_here, 0) / n_here
        val_left = quota[name]["val"] / n_here

        val_left = min(val_left, max(1.0 - test_left, 0.0))
        out = _greedy_stratified_groups(
            [(s, rows_by_skeleton[s]) for s in eligible],
            labels,
            {
                "test": test_left,
                "val": val_left,
                "train": max(1.0 - test_left - val_left, 0.0),
            },
            rng,
        )
        for side in assigned:
            assigned[side].extend(out[side])

    test = sorted(
        [i for s in assigned["test"] for i in rows_by_skeleton[s]] + forced_rows
    )
    val = sorted(i for s in assigned["val"] for i in rows_by_skeleton[s])
    train = sorted(
        [i for s in assigned["train"] for i in rows_by_skeleton[s]]
        + [i for s in dirty_skeletons for i in rows_by_skeleton[s]]
    )

    test_set = set(test)
    diagnostic = {
        flat: sorted(rows)
        for flat, rows in groups.items()
        if len(rows) >= 2 and all(i in test_set for i in rows)
    }

    probe_masked: List[int] = []
    if mask_probe_labels:
        probe_skeletons = [
            s for s in dirty_skeletons
            if sum(1 for i in rows_by_skeleton[s] if unambiguous[i]) >= 2
            and any(not unambiguous[i] for i in rows_by_skeleton[s])
        ]
        probe_skeletons.sort()
        rng.shuffle(probe_skeletons)
        held = probe_skeletons[: len(probe_skeletons) // 2]
        probe_masked = sorted(
            i for s in held for i in rows_by_skeleton[s] if not unambiguous[i]
        )

    train_anchor = [i for i in train if unambiguous[i]]
    train_ambiguous = [i for i in train if not unambiguous[i]]

    split = Split(
        domain=domain, train=train, val=val, test=test,
        train_anchor=train_anchor, train_ambiguous=train_ambiguous,
        diagnostic_groups=diagnostic, probe_masked=probe_masked, seed=seed,
    )
    _assert_valid(split, unambiguous, evaluable, skeleton, groups)
    _report_composition(domain, table, split, is_achiral, in_pool, quota,
                        len(reachable), len(forced_test), target)
    _report_annotation_disagreements(domain, table, index, split, unambiguous)
    return split


def _report_composition(
    domain: str,
    table: pd.DataFrame,
    split: Split,
    is_achiral: np.ndarray,
    in_pool: np.ndarray,
    quota: Dict[str, Dict[str, int]],
    n_reachable: int,
    n_forced: int,
    target: Optional[float] = None,
) -> None:
    p_ach = float(is_achiral[in_pool].sum()) / max(int(in_pool.sum()), 1)
    applied = (f"pool {100 * p_ach:.1f}% achiral" if target is None else
               f"pool {100 * p_ach:.1f}% achiral, target {100 * target:.1f}% "
               f"(`SPLIT_TARGET_ACHIRAL`)")
    print(f"\n  [{domain}] composition ({int(in_pool.sum())} annotated rows, "
          f"{applied}; forced {n_forced}/{n_reachable} stereoisomer groups into "
          f"test)")
    for side in ("train", "val", "test"):
        idx = np.array(getattr(split, side), dtype=int)
        ach = int(is_achiral[idx].sum())
        share = 100 * ach / max(len(idx), 1)
        if side == "train":
            print(f"    {side:<5} {len(idx):>5} rows, {ach:>5} achiral "
                  f"({share:.1f}%)")
        else:
            target = quota["achiral"][side] + quota["specified"][side]
            print(f"    {side:<5} {len(idx):>5} rows, {ach:>5} achiral "
                  f"({share:.1f}%), specified {len(idx) - ach:>4}  "
                  f"[target {target}: {quota['achiral'][side]} achiral / "
                  f"{quota['specified'][side]} specified]")


def _report_annotation_disagreements(
    domain: str,
    table: pd.DataFrame,
    index,
    split: Split,
    unambiguous: np.ndarray,
) -> None:
    smiles = [str(s) for s in table["smiles"].values]
    cls = table["stereo_class"].values
    val_test = sorted(set(split.val) | set(split.test))
    where = {i: ("val" if i in set(split.val) else "test") for i in val_test}

    inexact_single = [
        i for i in range(len(smiles))
        if len(index[smiles[i]]) == 1 and not index[smiles[i]].exact
    ]
    fallback = [i for i in range(len(smiles)) if not index[smiles[i]].geometry_verified]

    barred = [i for i in range(len(smiles))
              if unambiguous[i] and cls[i] == "unspecified"]
    by_side: Dict[str, int] = defaultdict(int)
    for i in barred:
        by_side[where.get(i, "train")] += 1
    assert by_side["val"] == 0 and by_side["test"] == 0, by_side

    print(f"\n  [{domain}] annotation vs enumeration, both directions:")
    print(f"    excluded from val/test -- |Z|=1 by sampling only (exact=False): "
          f"{len(inexact_single)}  {inexact_single}")
    print(f"    excluded from val/test -- geometry filter rejected all of Z(m): "
          f"{len(fallback)}  {fallback}")
    print(f"      (both sets are train-side: "
          f"{sum(1 for i in inexact_single + fallback if i not in where)}/"
          f"{len(inexact_single) + len(fallback)} in train)")
    print(f"    excluded from val/test -- table says `unspecified` though the "
          f"enumerator confirms one configuration: {len(barred)}  "
          f"{dict(sorted(by_side.items()))}")
    if barred:
        print(f"      (all train-side, and they are anchors: |Z|=1. Barring them "
              f"from evaluation is what a val/test row reading `unspecified` "
              f"would falsify.)")


def _assert_valid(
    split: Split,
    unambiguous: np.ndarray,
    evaluable: np.ndarray,
    skeleton: np.ndarray,
    groups: Dict[str, List[int]],
) -> None:
    tr, va, te = set(split.train), set(split.val), set(split.test)
    assert not (tr & va) and not (tr & te) and not (va & te), "split overlap"

    bad = [i for i in va | te if not unambiguous[i]]
    assert not bad, f"{len(bad)} unresolved molecules reached val/test: {bad[:10]}"

    barred = [i for i in va | te if not evaluable[i]]
    assert not barred, (
        f"{len(barred)} `unspecified` molecules reached val/test: {barred[:10]}"
    )

    side = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        for i in idx:
            s = skeleton[i]
            assert side.setdefault(s, name) == name, f"skeleton {s} spans splits"

    for flat, rows in groups.items():
        if len(rows) < 2:
            continue
        sides = {side[skeleton[i]] for i in rows}
        assert len(sides) == 1, f"stereoisomer group {flat} spans splits: {sides}"

    for flat, rows in split.diagnostic_groups.items():
        assert all(i in te for i in rows), f"diagnostic group {flat} not in test"
        assert len(rows) >= 2, f"diagnostic group {flat} has <2 members"

    assert set(split.probe_masked) <= tr, "masked probe rows must be train-side"
    assert set(split.train_anchor) | set(split.train_ambiguous) == tr

    assert not (set(split.train_ambiguous) & (va | te))


def split_path(domain: str, seed: int = config.SPLIT_SEED) -> str:
    return os.path.join(
        config.CACHE, "splits",
        f"{domain}-v{config.split_version(domain)}-seed{seed}"
        f"-c{CANDIDATE_INDEX_VERSION}.json",
    )


def get_split(domain: str, rebuild: bool = False) -> Split:
    path = split_path(domain)
    if os.path.exists(path) and not rebuild:
        return Split.load(path)
    split = build_split(domain, seed=config.SPLIT_SEED)
    split.save(path)
    return split

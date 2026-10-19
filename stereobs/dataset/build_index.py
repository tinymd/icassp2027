"""Build stereo classes, skeleton groups, candidate indices, and corpus statistics.

Reads raw corpora and writes aligned artifacts under data/<domain>/index."""

import argparse
import json
import os
import pickle
from collections import Counter, defaultdict
from typing import Optional

import pandas as pd

from .candidates import (
    CANDIDATE_INDEX_VERSION,
    build_candidate_index,
    load_index,
    save_index,
    summarize as summarize_candidates,
)
from .registry import DATASETS, get
from .stereo import CLASSES, build_class_index, build_groups, stereo_profile

MISSING = object()

DATA_ROOT = os.path.dirname(get("bace").dir)


def label_signature(df, label_cols):
    sub = df[label_cols]
    return [
        tuple(MISSING if pd.isna(v) else v for v in row)
        for row in sub.itertuples(index=False, name=None)
    ]


def _pair_disagrees(sig_a, sig_b):
    return any(
        a is not MISSING and b is not MISSING and a != b
        for a, b in zip(sig_a, sig_b)
    )


def group_label_stats(groups, signatures):
    stats = {
        "n_groups": len(groups),
        "n_molecules": sum(len(v) for v in groups.values()),
        "groups_diff_label_strict": 0,
        "groups_same_label_strict": 0,
        "groups_diff_label_naive": 0,
        "groups_same_label_naive": 0,
        "groups_mixed_strict": 0,
        "groups_no_comeasured_task": 0,
        "pairs_diff_label_strict": 0,
        "pairs_same_label_strict": 0,
        "size_distribution": {
            str(k): v for k, v in sorted(Counter(len(v) for v in groups.values()).items())
        },
    }
    for idxs in groups.values():
        sigs = [signatures[i] for i in idxs]
        if len(set(sigs)) == 1:
            stats["groups_same_label_naive"] += 1
        else:
            stats["groups_diff_label_naive"] += 1

        n_diff = n_same = n_comparable = 0
        for a in range(len(sigs)):
            for b in range(a + 1, len(sigs)):
                comparable = any(
                    x is not MISSING and y is not MISSING
                    for x, y in zip(sigs[a], sigs[b])
                )
                n_comparable += comparable
                if _pair_disagrees(sigs[a], sigs[b]):
                    n_diff += 1
                elif comparable:
                    n_same += 1
        if not n_comparable:
            stats["groups_no_comeasured_task"] += 1
        if n_diff:
            stats["groups_diff_label_strict"] += 1
            if n_same:
                stats["groups_mixed_strict"] += 1
        elif n_comparable:
            stats["groups_same_label_strict"] += 1
        stats["pairs_diff_label_strict"] += n_diff
        stats["pairs_same_label_strict"] += n_same
    return stats


def pct(part, whole):
    return 0.0 if not whole else round(100.0 * part / whole, 2)


def label_balance(df, label_cols):
    rates = []
    for col in label_cols:
        obs = df[col].dropna()
        if len(obs) and set(obs.unique()) <= {0, 1, 0.0, 1.0}:
            rates.append(float(obs.mean()))
    if not rates:
        return {"n_binary_tasks": 0}
    rates.sort()
    return {
        "n_binary_tasks": len(rates),
        "pos_rate_min": round(100 * rates[0], 2),
        "pos_rate_median": round(100 * rates[len(rates) // 2], 2),
        "pos_rate_max": round(100 * rates[-1], 2),
    }


def duplicate_report(profiles, signatures):
    bycan = defaultdict(list)
    for i, prof in enumerate(profiles):
        bycan[prof.canonical_smiles].append(i)

    dup_molecules = consistent = contradicting = 0
    contradicting_rows = []
    for idxs in bycan.values():
        if len(idxs) < 2:
            continue
        dup_molecules += 1
        if len({signatures[i] for i in idxs}) > 1:
            contradicting += 1
            contradicting_rows.extend(idxs)
        else:
            consistent += 1
    return {
        "duplicate_molecules": dup_molecules,
        "duplicates_label_consistent": consistent,
        "duplicates_label_contradicting": contradicting,
        "rows_in_contradicting_duplicates": sorted(contradicting_rows),
    }


def seed_candidates_from(spec, source_key: str, smiles) -> int:
    src = get(source_key)
    if src.key == spec.key:
        raise SystemExit(
            "--reuse-candidates must name a different dataset; "
            f"got {source_key!r} for {spec.key!r}"
        )
    src_index = load_index(src.candidates_path, src.key)

    index = {}
    if os.path.exists(spec.candidates_path):
        index = load_index(spec.candidates_path, spec.key)
    wanted = list(dict.fromkeys(str(s) for s in smiles))
    borrowed = [s for s in wanted if s not in index and s in src_index]
    for s in borrowed:
        index[s] = src_index[s]
    missing = [s for s in wanted if s not in index]

    print(f"\n  reusing {src.key}'s candidate index with --reuse-candidates:")
    print(f"    {len(borrowed)} of {len(wanted)} recorded SMILES took Z(m) from "
          f"{src.key}")
    if missing:
        print(f"    {len(missing)} have no entry there and will be enumerated "
              f"(e.g. {missing[:3]!r})")
    else:
        print("    nothing left to enumerate")
    save_index(spec.candidates_path, spec.key, index)
    return len(index)


def build(spec, workers: int = 1, chunksize: int = 4,
          reuse: Optional[str] = None):
    os.makedirs(spec.index_dir, exist_ok=True)

    df = spec.load_raw(aligned=False)
    print(f"\n{'=' * 66}\n{spec.key}: {spec.raw_path}")
    print(f"  {len(df)} molecules x {df.shape[1]} columns  ({spec.task_type})")

    profiles, keep = [], []
    for i, smi in enumerate(df[spec.smiles_col]):
        try:
            profiles.append(stereo_profile(str(smi)))
            keep.append(i)
        except ValueError:
            pass
    n_dropped = len(df) - len(keep)
    if n_dropped:
        print(f"  dropped {n_dropped} unparseable SMILES; "
              f"index covers the remaining {len(keep)} rows")
        df = df.iloc[keep].reset_index(drop=True)

    class_index = build_class_index(p.stereo_class for p in profiles)
    groups = build_groups(profiles)

    total = len(df)
    print("\n  stereo class (tetrahedral centers + double-bond E/Z):")
    class_counts = {}
    for c in CLASSES:
        n = len(class_index[c])
        class_counts[c] = {"count": n, "pct": pct(n, total)}
        print(f"    {c:<12} {n:>5}  {pct(n, total):>5.2f}%")

    n_partial = sum(1 for p in profiles if 0 < p.n_unspecified < p.n_elements)
    n_ez_only = sum(1 for p in profiles if p.n_tetrahedral == 0 and p.n_elements > 0)
    print(f"    (partially specified, counted as unspecified: {n_partial})")
    print(f"    (E/Z stereo but no chiral center: {n_ez_only})")

    label_cols = spec.label_columns(df)
    signatures = label_signature(df, label_cols)

    dups = duplicate_report(profiles, signatures)
    if dups["duplicate_molecules"]:
        print(f"\n  duplicate molecules (same canonical isomeric SMILES): "
              f"{dups['duplicate_molecules']}")
        print(f"    label-consistent:  {dups['duplicates_label_consistent']}")
        print(f"    CONTRADICTING:     {dups['duplicates_label_contradicting']}"
              f"  ({len(dups['rows_in_contradicting_duplicates'])} rows)")
        if dups["duplicates_label_contradicting"]:
            print("    -> these rows teach conflicting targets; resolve before "
                  "training (row list in stereo_stats.json)")

    gstats = group_label_stats(groups, signatures)
    ng = gstats["n_groups"]
    print(
        f"\n  stereoisomer groups (same skeleton, all members specified, >= 2):"
        f"\n    {ng} groups covering {gstats['n_molecules']} molecules"
    )
    for size, n in gstats["size_distribution"].items():
        print(f"      size {size}: {n} groups")
    print("    label disagreement across configurations:")
    print(f"      diff label (strict, co-measured task differs): "
          f"{gstats['groups_diff_label_strict']:>4}  "
          f"{pct(gstats['groups_diff_label_strict'], ng):>5.2f}%")
    print(f"      same label (strict):                           "
          f"{gstats['groups_same_label_strict']:>4}  "
          f"{pct(gstats['groups_same_label_strict'], ng):>5.2f}%")
    if gstats["groups_diff_label_naive"] != gstats["groups_diff_label_strict"]:
        print(f"      diff label (naive, counts missingness):        "
              f"{gstats['groups_diff_label_naive']:>4}  "
              f"{pct(gstats['groups_diff_label_naive'], ng):>5.2f}%"
              f"   <-- inflated by NaN, do not report")
    if gstats["groups_no_comeasured_task"]:
        print(f"      groups with no co-measured task (unusable):    "
              f"{gstats['groups_no_comeasured_task']:>4}")
    npair = gstats["pairs_same_label_strict"] + gstats["pairs_diff_label_strict"]
    print(f"      member pairs, diff label: {gstats['pairs_diff_label_strict']:>5}  "
          f"{pct(gstats['pairs_diff_label_strict'], npair):>5.2f}%")
    print(f"      member pairs, same label: {gstats['pairs_same_label_strict']:>5}  "
          f"{pct(gstats['pairs_same_label_strict'], npair):>5.2f}%")
    if gstats["groups_mixed_strict"]:
        print(f"      (groups >2 with both agreeing and differing pairs: "
              f"{gstats['groups_mixed_strict']})")

    with open(spec.class_index_path, "wb") as f:
        pickle.dump(class_index, f)
    with open(spec.groups_path, "wb") as f:
        pickle.dump(groups, f)

    group_id = {}
    for gid, (flat, idxs) in enumerate(sorted(groups.items())):
        for i in idxs:
            group_id[i] = gid
    table = pd.DataFrame(
        {
            "index": range(len(df)),
            "source_row": keep,
            "smiles": df[spec.smiles_col].values,
            "stereo_class": [p.stereo_class for p in profiles],
            "n_stereo_elements": [p.n_elements for p in profiles],
            "n_unspecified": [p.n_unspecified for p in profiles],
            "n_tetrahedral": [p.n_tetrahedral for p in profiles],
            "n_unspecified_tetrahedral": [p.n_unspecified_tetrahedral for p in profiles],
            "canonical_smiles": [p.canonical_smiles for p in profiles],
            "flat_smiles": [p.flat_smiles for p in profiles],
        }
    )
    table["group_id"] = table["index"].map(group_id).astype("Int64")
    table.to_csv(spec.table_path, index=False)

    print(f"\n  candidate sets (Z(m), geometric filter on):", flush=True)
    if reuse:
        seed_candidates_from(spec, reuse, df[spec.smiles_col].tolist())
    cand_index = build_candidate_index(
        spec, smiles=df[spec.smiles_col].tolist(),
        workers=workers, chunksize=chunksize,
    )
    cand_stats = summarize_candidates(cand_index)
    print(f"    n_ambiguous              {cand_stats['n_ambiguous']:>7}")
    print(f"    n_resolved               {cand_stats['n_resolved']:>7}  "
          f"(|Z|=1, exact, geometry-vetted)")
    print(f"    n_geometry_unverified    {cand_stats['n_geometry_unverified']:>7}"
          f"   <-- marginal taken over unbuildable assignments")
    print(f"    n_invalid_total          {cand_stats['n_invalid_total']:>7}  "
          f"candidates the geometric filter rejected")
    print(f"    n_subsampled             {cand_stats['n_subsampled']:>7}")
    print(f"    mean |Z| over ambiguous  "
          f"{cand_stats['mean_forwards_ambiguous']:>7.2f}")
    if cand_stats["n_resolved"] != cand_stats["n_unambiguous"]:
        print(f"    ({cand_stats['n_unambiguous'] - cand_stats['n_resolved']} rows "
              f"have |Z|=1 that is a sampling or filter artifact, not a fact)")

    stats = {
        "dataset": spec.key,
        "raw_file": spec.raw_file,
        "n_molecules": total,
        "n_rows_in_csv": total + n_dropped,
        "n_unparseable_dropped": n_dropped,
        "task_type": spec.task_type,
        "n_label_columns": len(label_cols),
        "duplicates": dups,
        "label_balance": label_balance(df, label_cols),
        "stereo_class": class_counts,
        "n_partially_specified": n_partial,
        "n_ez_only": n_ez_only,
        "stereoisomer_groups": gstats,
        "candidate_index": {
            "version": CANDIDATE_INDEX_VERSION,
            "path": os.path.relpath(spec.candidates_path, DATA_ROOT),
            **cand_stats,
        },
    }
    with open(spec.stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n  wrote:")
    for path in (spec.class_index_path, spec.groups_path, spec.table_path,
                 spec.candidates_path, spec.stats_path):
        print(f"    {os.path.relpath(path, DATA_ROOT)}")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset", default="all", choices=[*sorted(DATASETS), "all"],
    )
    ap.add_argument("--workers", type=int, default=1,
                    help="processes for candidate enumeration; 1 runs in-process")
    ap.add_argument("--chunksize", type=int, default=4)
    ap.add_argument(
        "--reuse-candidates", default=None, metavar="DATASET",
        help=(
            "take Z(m) for shared molecules from this dataset's candidate index "
            "instead of enumerating them, keeping only SMILES this dataset also "
            "has. For a label-filtered variant of a parent table, where the "
            "molecules are a subset and the enumeration is pure repetition."
        ),
    )
    args = ap.parse_args()
    if args.reuse_candidates and args.dataset == "all":
        raise SystemExit("--reuse-candidates names one source; use --dataset "
                         "with it rather than --dataset all")
    keys = sorted(DATASETS) if args.dataset == "all" else [args.dataset]
    for key in keys:
        build(get(key), workers=args.workers, chunksize=args.chunksize,
              reuse=args.reuse_candidates)


if __name__ == "__main__":
    main()

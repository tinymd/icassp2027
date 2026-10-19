"""Validate per-seed records and aggregate task/ranking metrics into CSV/TXT tables."""

import argparse
import csv
import json
import os
import statistics

from ..dataset.candidates import CANDIDATE_INDEX_VERSION
from .. import config, determinism

ROW_ORDER = [

    "fp-rf", "fp-rf-em-gb",
    "dmpnn", "chienn-recipe-do10-wd05",
    "chienn-recipe-ez-do10-wd05", "ours-chienn-ez-early-off-epi-qt-do10-wd05",
    "dmpnn-stereo-recipe-do10-wd05",
    "ours-dmpnn-bramp-early-off-epi-qt-do10-wd05",
    "molkg-recipe-do10-wd05", "ours-molkg-early-off-epi-qt-do10-wd05",
    "chienn-recipe-ez-do10-wd05-e100",
    "ours-chienn-ez-early-off-epi-qt-do10-wd05-e100-tau10",
    "molkg-recipe-do10-wd05-e100",
    "ours-molkg-early-off-epi-qt-do10-wd05-e100-tau10",
]

COLUMNS = [
    ("n_test_scored", "n", "{:d}", "same"),
    ("macro_auc", "AUC", "{:.4f}", "mean_sd"),
    ("macro_ap", "AP", "{:.4f}", "mean_sd"),
    ("achiral_macro_auc", "AUC-ach", "{:.4f}", "mean_sd"),
    ("specified_macro_auc", "AUC-spec", "{:.4f}", "mean_sd"),
    ("jaccard", "J", "{:.4f}", "mean_sd"),
    ("achiral_jaccard", "J-ach", "{:.4f}", "mean_sd"),
    ("specified_jaccard", "J-spec", "{:.4f}", "mean_sd"),
    ("pair_accuracy", "pair", "{:.3f}", "mean_sd"),
    ("pair_ci_low", "lo", "{:.3f}", "ci_lo"),
    ("pair_ci_high", "hi", "{:.3f}", "ci_hi"),
    ("pair_tie_frac", "ties", "{:.3f}", "mean"),
    ("common_macro_auc", "AUC-C", "{:.4f}", "mean"),
    ("post_gamma_mean", "gamma", "{:.3f}", "mean"),
    ("post_q_max_mean", "qmax", "{:.3f}", "mean"),
]

EXTRA = [("n_dropped", "same"), ("common_n", "same")]

SEEDED_FOREST_ROWS = {"fp-rf", "fp-rf-blind", "fp-rf-cand", "fp-rf-em",
                      "fp-rf-em-gb"}


def _width(kind: str) -> int:
    return 17 if kind == "mean_sd" else 9


def _decimals(fmt: str) -> int:
    return len(fmt.format(0.0).split(".")[1])


def _seeds_on_disk(row_dir: str):
    out = []
    for name in os.listdir(row_dir) if os.path.isdir(row_dir) else []:
        if name.startswith("seed") and name[4:].isdigit():
            if os.path.exists(os.path.join(row_dir, name, "result.json")):
                out.append(int(name[4:]))
    return sorted(out)


def load_repeats(domain: str):
    runs = []
    for key in ROW_ORDER:
        row_dir = os.path.join(config.RUNS, domain, key)
        for seed in _seeds_on_disk(row_dir):
            with open(os.path.join(row_dir, f"seed{seed}", "result.json")) as f:
                blob = json.load(f)
            row = dict(blob["test"])
            row["model"] = key
            row["n_test_scored"] = blob.get("n_test_scored", 0)
            row["n_dropped"] = blob.get("n_dropped", 0)
            common = blob.get("test_common")
            if common:
                row["common_n"] = common.get("n", 0)
                row["common_macro_auc"] = common.get("macro_auc")
            row["_seed"] = seed
            row["_best_epoch"] = blob["best_epoch"]
            row["_best_val"] = blob["best_val"]
            row["_seconds"] = blob["seconds"]

            row["_index_version"] = blob.get("candidate_index_version")
            row["_split"] = blob.get("split", {})
            row["_determinism"] = blob.get("determinism", {})
            runs.append(row)
    return runs


def _sd(vals):
    return statistics.stdev(vals) if len(vals) > 1 else None


def _combine(key: str, group) -> dict:
    group = sorted(group, key=lambda r: r["_seed"])
    row = {
        "model": key,
        "domain": group[0].get("domain"),
        "split": group[0].get("split", {}),
        "repeats": len(group),
        "seeds": "|".join(str(r["_seed"]) for r in group),
    }
    row["_seeds"] = [r["_seed"] for r in group]
    row["_best_epochs"] = [r["_best_epoch"] for r in group]
    row["_best_vals"] = [r["_best_val"] for r in group]
    row["_seconds"] = sum(r["_seconds"] for r in group)
    row["_index_version"] = group[0]["_index_version"]
    row["_split"] = group[0]["_split"]
    row["_determinism"] = group[0]["_determinism"]
    row["_dropped_all"] = [r["n_dropped"] for r in group]
    row["_scored_all"] = [r["n_test_scored"] for r in group]

    for ckey, _, _, kind in COLUMNS + [(k, "", "", kind) for k, kind in EXTRA]:
        vals = [float(r[ckey]) for r in group
                if isinstance(r.get(ckey), (int, float)) and r[ckey] == r[ckey]]
        if not vals:
            row[ckey] = None
            if kind in ("mean", "mean_sd"):
                row[f"{ckey}_sd"] = None
            continue
        if kind == "same":
            row[ckey] = int(vals[0])
        elif kind == "ci_lo":
            row[ckey] = min(vals)
        elif kind == "ci_hi":
            row[ckey] = max(vals)
        else:
            row[ckey] = statistics.fmean(vals)
            row[f"{ckey}_sd"] = _sd(vals)
    return row


def aggregate(runs):
    by_model = {}
    for r in runs:
        by_model.setdefault(r["model"], []).append(r)
    return [_combine(k, by_model[k]) for k in ROW_ORDER if k in by_model]


def _stale_note(rows) -> str:
    notes = []
    short = [r["model"] for r in rows if r["repeats"] < config.N_REPEATS]
    if short:
        notes.append(
            f"WARNING: {len(short)} row(s) have fewer than {config.N_REPEATS} "
            f"repeats -- their mean is over fewer runs: {', '.join(short)}"
        )
    bad_n = [f"{r['model']} {sorted(set(r['_scored_all']))}" for r in rows
             if len(set(r["_scored_all"])) > 1]
    if bad_n:
        notes.append(
            "WARNING: repeats disagree on n_test_scored ("
            + "; ".join(bad_n)
            + ") -- the featurizer is not repeatable and those rows are not "
              "comparable to the rest"
        )
    bad_drop = [r["model"] for r in rows if len(set(r["_dropped_all"])) > 1]
    if bad_drop:
        notes.append(
            "WARNING: repeats disagree on n_dropped: " + ", ".join(bad_drop)
        )
    flat = [r["model"] for r in rows
            if r["model"] in SEEDED_FOREST_ROWS
            and len(r.get("_best_vals") or ()) > 1
            and (r.get("macro_auc_sd") or 0.0) == 0.0]
    if flat:
        notes.append(
            f"WARNING: {', '.join(flat)} repeat exactly (sd 0.0000). The run "
            f"seed is supposed to reach `random_state` through the encoder's "
            f"`seed=` keyword, so identical repeats mean either pre-wiring runs "
            f"still on disk (rerun with --force) or the seed no longer arriving "
            f"-- the row is then one fit reported n times"
        )
    nondet = [r["model"] for r in rows if not r["_determinism"]]
    if nondet:
        notes.append(
            f"WARNING: {len(nondet)} row(s) carry no determinism record -- "
            f"they predate `stereobs.determinism`: {', '.join(nondet)}"
        )
    old_index = sorted({r["_index_version"] for r in rows
                        if r["_index_version"] != CANDIDATE_INDEX_VERSION})
    if old_index:
        notes.append(
            f"WARNING: {len(old_index)} run(s) built on candidate index "
            f"version(s) {old_index}, current is {CANDIDATE_INDEX_VERSION}"
        )
    splits = {tuple(sorted(r["_split"].items())) for r in rows if r["_split"]}
    if len(splits) > 1:
        notes.append(
            f"WARNING: {len(splits)} distinct splits among these runs -- they "
            f"are not comparable; rebuild the stale ones"
        )
    now = determinism.settings()
    versions = {d.get("torch") for r in rows for d in [r["_determinism"]]
                if d.get("torch")}
    if versions and versions != {now["torch"]}:
        notes.append(
            f"NOTE: recorded under torch {', '.join(sorted(versions))}, this "
            f"process has {now['torch']} -- a driver change can move the bits, "
            f"which is why this is reported and not enforced"
        )
    return "".join(n + "\n" for n in notes)


def _cell(row, key, fmt, kind) -> str:
    v = row.get(key)
    w = _width(kind)
    if v is None or (isinstance(v, float) and v != v):
        return " " * w
    if kind == "mean_sd":
        sd = row.get(f"{key}_sd")
        if sd is not None:
            return f"{fmt.format(v)} ± {sd:.{_decimals(fmt)}f}".rjust(w)
    return fmt.format(v).rjust(w)


def render(domain: str, rows) -> str:
    if not rows:
        return f"{domain}: no finished runs\n"
    head = f"{'model':14s}" + "".join(
        f"{lab:>{_width(kind)}}" for _, lab, _, kind in COLUMNS)
    sub = f"{'':14s}" + "".join(
        f"{'mean ± sd':>{_width(kind)}}" if kind == "mean_sd" else " " * _width(kind)
        for _, _, _, kind in COLUMNS)
    seeds = sorted({s for r in rows for s in r["_seeds"]})
    lines = [
        _stale_note(rows),
        f"=== {domain} (test), mean ± sd over {config.N_REPEATS} repeats "
        f"(seeds {', '.join(str(s) for s in seeds)})",
        "  lo/hi are the union of the per-seed pair-bootstrap intervals; "
        "columns without ± carry their sd in the CSV",
        head, sub, "-" * len(head),
    ]
    for r in rows:
        lines.append(f"{r['model']:14s}" + "".join(
            _cell(r, key, fmt, kind) for key, _, fmt, kind in COLUMNS))
    lines.append("")
    for r in rows:
        common = (f", of which {r['common_n']} are in the shared set"
                  if r.get("common_n") is not None else "")
        be, bv = r["_best_epochs"], r["_best_vals"]

        ep = f"{statistics.fmean(be):.1f}" + (
            f"±{_sd(be):.1f} [{min(be)},{max(be)}]"
            if len(be) > 1 and min(be) != max(be) else "")
        val = f"{statistics.fmean(bv):.4f}" + (
            f"±{_sd(bv):.4f}" if len(bv) > 1 and _sd(bv) else "")
        lines.append(
            f"  {r['model']:14s} best epoch {ep}  val {val}  "
            f"{r['_seconds'] / 60:.1f} min ({r['repeats']} run"
            f"{'s' if r['repeats'] > 1 else ''})  "
            f"scored {r['n_test_scored']} test rows{common}  "
            f"dropped {r['n_dropped']}"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="all", choices=["all", "odor_val200", "bace"])
    ap.add_argument("--out", default=os.path.join(config.RUNS, "tables"))
    args = ap.parse_args()

    domains = ["odor_val200", "bace"] if args.domain == "all" else [args.domain]
    config.ensure_dirs(args.out)
    for domain in domains:
        repeats = load_repeats(domain)
        rows = aggregate(repeats)
        text = render(domain, rows)
        print(text, flush=True)
        if not rows:
            continue

        keys = ["model", "domain", "repeats", "seeds", "split", "n_test_scored",
                "common_n", "common_macro_auc"]
        keys += [k for k in sorted({k for r in rows for k in r
                                    if not k.startswith("_")})
                 if k not in keys]
        csv_path = os.path.join(args.out, f"{domain}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

        per_seed = [{k: v for k, v in r.items() if not k.startswith("_")}
                    | {"seed": r["_seed"]} for r in repeats]
        skeys = ["model", "domain", "seed"]
        skeys += [k for k in sorted({k for r in per_seed for k in r})
                  if k not in skeys]
        seeds_path = os.path.join(args.out, f"{domain}_seeds.csv")
        with open(seeds_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=skeys, extrasaction="ignore")
            w.writeheader()
            w.writerows(per_seed)
        with open(os.path.join(args.out, f"{domain}.txt"), "w") as f:
            f.write(text)
        print(f"  -> {csv_path}\n  -> {seeds_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

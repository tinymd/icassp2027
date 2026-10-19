"""Run retained model/domain/seed cells concurrently or validate them with --dry-run."""

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import time
import traceback
from dataclasses import asdict
from typing import List, Optional, Tuple

from ..dataset.candidates import CANDIDATE_INDEX_VERSION
from .results_table import ROW_ORDER
from .. import config, determinism
from ..dataset import splits
from ..src import train

DOMAIN_ORDER = ["bace", "odor_val200"]

_DEVICE = "cuda:0"

_COUNTS: dict = {}


def _counts(domain: str) -> dict:
    if domain not in _COUNTS:
        _COUNTS[domain] = splits.get_split(domain).counts()
    return _COUNTS[domain]


def _init(device: str) -> None:
    global _DEVICE
    _DEVICE = device
    determinism.enable()


def cell_is_current(model: str, domain: str, seed: int) -> bool:
    run_dir = config.domain(domain).run_dir(model, seed)
    if not os.path.isfile(os.path.join(run_dir, "report.txt")):
        return False
    path = os.path.join(run_dir, "result.json")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            r = json.load(f)
    except (OSError, ValueError):
        return False
    if r.get("model") != model or r.get("domain") != domain:
        return False
    mc = config.model(model)
    # Neural records must also match encoder schedules, which are not fields
    # of TrainConfig. Legacy records without this provenance need a rerun.
    if mc.encoder not in ("morgan_rf", "morgan_rf_em"):
        if r.get("model_config") != config.model_settings(model):
            return False
    if r.get("candidate_index_version") != CANDIDATE_INDEX_VERSION:
        return False
    if r.get("split_version") != config.split_version(domain):
        return False
    if r.get("seed") != seed:
        return False
    now = determinism.settings()
    recorded = r.get("determinism", {})
    if any(recorded.get(k) != now[k] for k in determinism.GATED):
        return False
    tc = config.train_for(model, domain)
    if r.get("train_config") != asdict(tc):
        return False
    if r.get("selection_start") != train.selection_start_epoch(tc):
        return False
    return r.get("split") == _counts(domain)


def _run_cell(cell: Tuple[str, str, int, bool]
              ) -> Tuple[str, str, int, Optional[str], float, float, int]:
    model, domain, seed, force = cell
    run_dir = config.domain(domain).run_dir(model, seed)
    if not force and cell_is_current(model, domain, seed):
        return model, domain, seed, None, 0.0, float("nan"), 0
    config.ensure_dirs(run_dir)
    t0 = time.time()
    log_path = os.path.join(run_dir, "train.log")
    try:
        with open(log_path, "w") as log, contextlib.redirect_stdout(log):
            res = train.run(model, domain, device=_DEVICE, seed=seed)
            print(f"\n=== {model} / {domain} / seed {seed}: {res.test.report()}",
                  flush=True)
        return (model, domain, seed, None, time.time() - t0, res.best_val,
                len(determinism.captured()))
    except Exception as e:
        with open(log_path, "a") as log:
            traceback.print_exc(file=log)
        return (model, domain, seed, f"{type(e).__name__}: {e}",
                time.time() - t0, float("nan"), 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=os.environ.get("STEREOBS_DEVICE", "cuda:0"))
    ap.add_argument("--workers", type=int, default=1,
                    help="cells trained concurrently; they share the device")
    ap.add_argument("--domain", default="all", choices=["all"] + DOMAIN_ORDER)
    ap.add_argument("--only", default="",
                    help="comma-separated model keys, a subset of the table's rows")
    ap.add_argument("--seeds", default="",
                    help="comma-separated seeds; default is every seed in "
                         "config.SEEDS")
    ap.add_argument("--shard", default="",
                    help="i/N -- train every Nth cell of the todo list, so one "
                         "sweep per GPU does not race another")
    ap.add_argument("--force", action="store_true",
                    help="rerun cells whose result.json is already current")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate model/domain names and print cells without training")
    args = ap.parse_args()

    determinism.enable()
    models = [m.strip() for m in args.only.split(",") if m.strip()] or ROW_ORDER
    known = set(config.all_model_keys())
    unknown = [m for m in models if m not in known]
    if unknown:
        raise SystemExit(f"unknown model(s): {unknown}; choices: {sorted(known)}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or list(config.SEEDS)
    domains = DOMAIN_ORDER if args.domain == "all" else [args.domain]
    cells = [(m, d, s, args.force) for d in domains for m in models for s in seeds]

    todo = [c for c in cells if args.force or not cell_is_current(c[0], c[1], c[2])]

    skipped = len(cells) - len(todo)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {args.shard} is not i/N with 0 <= i < N")
        todo = todo[i::n]
    print(f"{len(cells)} cells, {skipped} skipped, "
          f"{len(todo)} to train on {args.device} with {args.workers} worker(s)"
          + (f", shard {args.shard}" if args.shard else ""), flush=True)
    if args.dry_run:
        for model, domain, seed, _force in todo:
            tc = config.train_for(model, domain)
            print(f"  {model} / {domain} / seed {seed} | epochs={tc.epochs} "
                  f"batch={tc.batch_size} lr={tc.lr:g}->{tc.lr_end:g} "
                  f"wd={tc.weight_decay:g} dropout={tc.dropout} "
                  f"posterior={tc.posterior_tau} tau0={tc.posterior_tau_start:g} "
                  f"selection_start={train.selection_start_epoch(tc)}")
        return 0

    failures: List[str] = []
    t_start = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.device,)) as pool:
        for (model, domain, seed, err, secs, best_val, nd) in pool.imap_unordered(
                _run_cell, todo):
            done += 1
            elapsed = time.time() - t_start

            tag = f"{model:14s} {domain:5s} {seed}"
            if err is not None:
                failures.append(f"{model}/{domain}/{seed}: {err}")
                print(f"[{done}/{len(todo)}] {tag} FAILED  {err}  "
                      f"({secs / 60:.1f} min)", flush=True)
            elif secs == 0.0:
                print(f"[{done}/{len(todo)}] {tag} skipped (already current)",
                      flush=True)
            else:
                print(f"[{done}/{len(todo)}] {tag} ok  val {best_val:.4f}  "
                      f"({secs / 60:.1f} min, {elapsed / 60:.1f} min elapsed)"
                      + (f"  ! {nd} nondeterministic op(s)" if nd else ""),
                      flush=True)

    print(f"\n{len(todo) - len(failures)}/{len(todo)} cells trained in "
          f"{(time.time() - t_start) / 60:.1f} min")
    if failures:
        for f in failures:
            print(f"FAILED: {f}")
        return 1
    print("now: python -m stereobs.cli.results_table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

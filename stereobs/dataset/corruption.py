"""Build and verify BACE configuration-drop artifacts for the paper ablations.

Selects nested training rows, exposes flattened candidates, and owns its CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .candidates import (
    CANDIDATE_INDEX_VERSION,
    K_EXACT,
    MAX_ENUMERATE,
    N_SAMPLES,
    REQUIRE_EMBEDDABLE,
    SEED as ENUMERATION_SEED,
    CandidateSet,
    enumerate_candidates,
    load_candidate_payload,
)
from .registry import DATASETS
from .stereo import stereo_profile

from .. import config
from .splits import get_split

CONFIG_DROP_SEED = config.SPLIT_SEED

POOL_CLASS = "specified"

MIN_CANDIDATES = 2


def pool_rows(domain: str) -> List[int]:
    import pandas as pd

    spec = DATASETS[domain]
    table = pd.read_csv(spec.table_path)
    cls = table["stereo_class"].values.astype(str)
    split = get_split(domain)
    return [int(r) for r in split.train if cls[int(r)] == POOL_CLASS]


def selection_order(
    rows: Sequence[int],
    recorded: Mapping[int, str],
    seed: int,
    domain: str,
) -> List[int]:

    def key(r: int) -> Tuple[bytes, int]:
        digest = hashlib.blake2b(
            f"{domain}|{int(seed)}|{recorded[int(r)]}".encode(), digest_size=8
        ).digest()
        return (digest, int(r))

    return sorted((int(r) for r in rows), key=key)


def selected_rows(order: Sequence[int], rate: float) -> List[int]:
    n = int(round(float(rate) * len(order)))
    return sorted(int(r) for r in order[:n])


def selection_digest(rows: Sequence[int], recorded: Mapping[int, str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for r in rows:
        h.update(f"{int(r)}\t{recorded[int(r)]}\n".encode())
    return h.hexdigest()


def artifact_path(domain: str, seed: int = CONFIG_DROP_SEED) -> str:
    return os.path.join(
        config.CACHE, "corruption",
        f"{domain}-v{config.CORRUPTION_VERSION}-seed{int(seed)}"
        f"-c{CANDIDATE_INDEX_VERSION}-s{config.split_version(domain)}.pkl",
    )


def sidecar_path(path: str) -> str:
    return os.path.splitext(path)[0] + ".json"


def _recorded_smiles(domain: str) -> List[str]:
    import pandas as pd

    table = pd.read_csv(DATASETS[domain].table_path)
    return [str(s) for s in table["smiles"].values]


def _enumerate_all(flats: Sequence[str], workers: int, verbose: bool):
    if workers <= 1:
        out = []
        for i, f in enumerate(flats):
            out.append(enumerate_candidates(f))
            if verbose and (i + 1) % 25 == 0:
                print(f"    {i + 1}/{len(flats)}", flush=True)
        return out

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(enumerate_candidates, flats, chunksize=2))


def build_payload(
    domain: str,
    seed: int = CONFIG_DROP_SEED,
    workers: int = 1,
    verbose: bool = True,
) -> Dict[str, Any]:
    recorded = _recorded_smiles(domain)
    rows = pool_rows(domain)
    if verbose:
        print(f"  pool: {len(rows)} `{POOL_CLASS}` rows in {domain} train", flush=True)

    prof = {int(r): stereo_profile(recorded[int(r)]) for r in rows}
    flat_of = {r: p.flat_smiles for r, p in prof.items()}
    distinct: List[str] = []
    seen: Dict[str, int] = {}
    for r in rows:
        f = flat_of[int(r)]
        if f not in seen:
            seen[f] = len(distinct)
            distinct.append(f)

    if verbose:
        print(f"  enumerating {len(distinct)} distinct flat forms "
              f"({len(rows) - len(distinct)} row(s) share one)", flush=True)
    sets = _enumerate_all(distinct, workers, verbose)

    index: Dict[str, CandidateSet] = {}
    excluded: List[Dict[str, Any]] = []
    n_exact = n_geo_unverified = n_true_missing = 0
    z_hist: Dict[str, int] = {}
    for f, cs in zip(distinct, sets):
        if len(cs) < MIN_CANDIDATES:
            excluded.append({"flat": f, "z_size": len(cs), "k": cs.k})
            continue
        index[f] = cs
        n_exact += int(cs.exact)
        n_geo_unverified += int(not cs.geometry_verified)
        z_hist[str(len(cs))] = z_hist.get(str(len(cs)), 0) + 1

    pool: List[Dict[str, Any]] = []
    for r in sorted(rows):
        r = int(r)
        f = flat_of[r]
        if f not in index:
            continue

        in_z = prof[r].canonical_smiles in index[f].candidates
        n_true_missing += int(not in_z)
        pool.append({
            "row": r,
            "recorded": recorded[r],
            "flat": f,
            "k_recorded": int(prof[r].n_unspecified),
            "truth_in_Z": bool(in_z),
        })

    excluded_rows = [int(r) for r in rows if flat_of[int(r)] not in index]
    for e in excluded:
        e["rows"] = [int(r) for r in rows if flat_of[int(r)] == e["flat"]]

    order = selection_order([p["row"] for p in pool], recorded, seed, domain)
    per_rate = {
        f"{rate:.2f}": {
            "rows": selected_rows(order, rate),
            "count": len(selected_rows(order, rate)),
        }
        for rate in config.CONFIG_DROP_RATES
    }
    stats = {
        "n_pool_raw": len(rows),
        "n_pool": len(pool),
        "n_flat_forms": len(index),
        "n_excluded_singleton": len(excluded),
        "n_excluded_rows": len(excluded_rows),
        "n_flat_collisions": len(rows) - len(distinct),
        "n_exact": n_exact,
        "n_subsampled": len(index) - n_exact,
        "n_geometry_unverified": n_geo_unverified,
        "n_true_missing": n_true_missing,
        "z_size_histogram": z_hist,
        "total_forwards": int(sum(len(cs) for cs in index.values())),
        "per_rate_forwards": {
            f"{rate:.2f}": int(sum(len(index[flat_of[r]]) for r in selected_rows(order, rate)))
            for rate in config.CONFIG_DROP_RATES
        },
    }
    return {
        "version": config.CORRUPTION_VERSION,
        "domain": domain,
        "candidate_index_version": CANDIDATE_INDEX_VERSION,
        "split_version": config.split_version(domain),
        "split_seed": config.SPLIT_SEED,
        "selection_seed": int(seed),
        "selection_rule": {
            "digest": "blake2b-8",
            "key": "{domain}|{seed}|{recorded_smiles}",
            "take": "prefix",
        },
        "rules": {
            "k_exact": K_EXACT,
            "n_samples": N_SAMPLES,
            "max_enumerate": MAX_ENUMERATE,
            "require_embeddable": REQUIRE_EMBEDDABLE,
            "seed": ENUMERATION_SEED,
        },
        "pool": pool,
        "order": order,
        "index": index,
        "excluded": excluded,
        "stats": stats,
        "per_rate": per_rate,
    }


def _assert_valid(payload: Dict[str, Any], domain: str, seed: int) -> None:
    """Reject artifacts with stale versions, changed rows, or invalid flattened candidates."""
    rebuild = f"rebuild: python -m stereobs.dataset.corruption --dataset {domain}"
    got = payload.get("version")
    if got != config.CORRUPTION_VERSION:
        raise ValueError(f"corruption v{got}, expected v{config.CORRUPTION_VERSION}; {rebuild}")
    if payload.get("domain") != domain:
        raise ValueError(f"artifact domain {payload.get('domain')!r}, expected {domain!r}")
    for key, live in (
        ("candidate_index_version", CANDIDATE_INDEX_VERSION),
        ("split_version", config.split_version(domain)),
        ("split_seed", config.SPLIT_SEED),
    ):
        if payload.get(key) != live:
            raise ValueError(
                f"corruption {key}={payload.get(key)!r}, expected {live!r}; {rebuild}"
            )
    if payload.get("selection_seed") != int(seed):
        raise ValueError(f"selection seed {payload.get('selection_seed')!r}, expected {seed}")

    pool = payload["pool"]
    index = payload["index"]
    stats = payload["stats"]
    if len(pool) + stats["n_excluded_rows"] != stats["n_pool_raw"]:
        raise ValueError(
            f"pool inconsistent: {len(pool)} kept + {stats['n_excluded_rows']} excluded "
            f"!= {stats['n_pool_raw']} total"
        )
    for cs in index.values():
        if len(cs) < MIN_CANDIDATES:
            raise ValueError(f"flat {cs.smiles!r} has only {len(cs)} candidates; {rebuild}")
    if stats.get("n_flat_forms") != len(index):
        raise ValueError(
            f"n_flat_forms={stats.get('n_flat_forms')!r} != {len(index)} indices; {rebuild}"
        )

    live_cls = _table_column(domain, "stereo_class")
    live_smi = _recorded_smiles(domain)
    train = set(get_split(domain).train)
    for entry in pool:
        r = int(entry["row"])
        if r not in train:
            raise ValueError(f"selected row {r} is outside {domain} train; {rebuild}")
        if live_cls[r] != POOL_CLASS:
            raise ValueError(
                f"row {r} class {live_cls[r]!r}, expected {POOL_CLASS!r}; {rebuild}"
            )
        if live_smi[r] != entry["recorded"]:
            raise ValueError(
                f"row {r} recorded {entry['recorded']!r} != {live_smi[r]!r}; {rebuild}"
            )
        flat = stereo_profile(live_smi[r]).flat_smiles
        if flat != entry["flat"]:
            raise ValueError(
                f"row {r} flat {entry['flat']!r} != current {flat!r}; {rebuild}"
            )
        if flat not in index:
            raise ValueError(f"row {r} has no flattened candidate set; {rebuild}")
    for flat in index:
        if stereo_profile(flat).flat_smiles != flat:
            raise ValueError(f"flat form {flat!r} still contains configuration; {rebuild}")


def _table_column(domain: str, column: str) -> List[str]:
    import pandas as pd

    return [str(v) for v in pd.read_csv(DATASETS[domain].table_path)[column].values]


def save_payload(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    with open(sidecar_path(path), "w") as f:
        json.dump(_sidecar(payload), f, indent=1, sort_keys=True)


def _sidecar(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "version": payload["version"],
        "domain": payload["domain"],
        "candidate_index_version": payload["candidate_index_version"],
        "split_version": payload["split_version"],
        "split_seed": payload["split_seed"],
        "selection_seed": payload["selection_seed"],
        "selection_rule": payload["selection_rule"],
        "rules": payload["rules"],
        "stats": payload["stats"],
        "pool": [dict(e) for e in payload["pool"]],
        "flat_forms": {
            flat: {
                "candidates": list(cs.candidates),
                "k": cs.k,
                "exact": cs.exact,
                "n_invalid": cs.n_invalid,
                "geometry_verified": cs.geometry_verified,
            }
            for flat, cs in payload["index"].items()
        },
        "excluded": payload["excluded"],
        "per_rate": {
            rate: {"count": v["count"], "rows": v["rows"]}
            for rate, v in payload["per_rate"].items()
        },
    }


def load_payload(path: str, domain: str, seed: int = CONFIG_DROP_SEED) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no configuration-dropout artifact at {path}\n"
            f"  build it with: python -m stereobs.dataset.corruption --dataset {domain}"
        )
    payload = load_candidate_payload(path)
    _assert_valid(payload, domain, seed)
    return payload


def check_sidecar(path: str, domain: str, seed: int = CONFIG_DROP_SEED) -> None:
    payload = load_payload(path, domain, seed)
    with open(sidecar_path(path)) as f:
        side = json.load(f)
    if _sidecar(payload) != side:
        raise ValueError(
            f"{sidecar_path(path)} does not match {path}; rebuild both with "
            f"python -m stereobs.dataset.corruption --dataset {domain}"
        )


@dataclass(frozen=True)
class Corruption:
    """One nested rate selection and its replacement candidate sets, with provenance."""

    domain: str
    rate: float
    seed: int
    version: int
    rows: Tuple[int, ...]
    flat: Mapping[int, str]
    index: Mapping[str, CandidateSet]
    n_pool: int
    digest: str
    stats: Mapping[str, Any]

    def flat_for(self, row: int) -> Optional[str]:
        return self.flat.get(int(row))

    def summary(self) -> Dict[str, Any]:
        return {
            "rate": float(self.rate),
            "n_selected": len(self.rows),
            "n_pool": int(self.n_pool),
            "selection_seed": int(self.seed),
            "version": int(self.version),
            "digest": self.digest,
            "n_excluded_singleton": int(self.stats.get("n_excluded_rows", 0)),
            "n_true_missing": int(self.stats.get("n_true_missing", 0)),
            "n_subsampled": int(self.stats.get("n_subsampled", 0)),
        }

_LOADED: Dict[Tuple[str, int], Dict[str, Any]] = {}
_SELECTED: Dict[Tuple[str, float, int], Optional["Corruption"]] = {}


def load(domain: str, seed: int = CONFIG_DROP_SEED) -> Dict[str, Any]:
    key = (domain, int(seed))
    if key not in _LOADED:
        _LOADED[key] = load_payload(artifact_path(domain, seed), domain, seed)
    return _LOADED[key]


def selection(
    rate: float,
    domain: str,
    seed: int = CONFIG_DROP_SEED,
) -> Optional[Corruption]:
    key = (domain, float(rate), int(seed))
    if key not in _SELECTED:
        _SELECTED[key] = _selection(rate, domain, seed)
    return _SELECTED[key]


def _selection(
    rate: float,
    domain: str,
    seed: int = CONFIG_DROP_SEED,
) -> Optional[Corruption]:
    rate = float(rate)
    if rate <= 0.0:
        return None
    payload = load(domain, seed)
    order = payload["order"]
    rows = tuple(selected_rows(order, rate))
    recorded = {int(e["row"]): e["recorded"] for e in payload["pool"]}
    flat = {int(e["row"]): e["flat"] for e in payload["pool"]}
    return Corruption(
        domain=domain,
        rate=rate,
        seed=int(seed),
        version=int(payload["version"]),
        rows=rows,
        flat={r: flat[r] for r in rows},
        index=payload["index"],
        n_pool=int(payload["stats"]["n_pool"]),
        digest=selection_digest(rows, recorded),
        stats=payload["stats"],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=CONFIG_DROP_SEED)
    ap.add_argument("--select", type=float, default=None,
                    help="print the rows a rate selects and stop")
    ap.add_argument("--check-only", action="store_true",
                    help="validate the artifact and the sidecar, build nothing")
    ap.add_argument("--digest", nargs=2, metavar=("DOMAIN", "SEED"),
                    help="print the digest of every rate's selection")
    args = ap.parse_args(argv)

    if args.digest:
        domain, seed = args.digest[0], int(args.digest[1])
        payload = load(domain, seed)
        recorded = {int(e["row"]): e["recorded"] for e in payload["pool"]}
        for rate in config.CONFIG_DROP_RATES:
            rows = selected_rows(payload["order"], rate)
            print(f"{rate:.2f}\t{len(rows)}\t{selection_digest(rows, recorded)}")
        return 0

    path = artifact_path(args.dataset, args.seed)
    if not args.check_only:
        payload = build_payload(args.dataset, args.seed, args.workers)
        save_payload(path, payload)
        print(json.dumps({"stats": payload["stats"], "per_rate": payload["per_rate"]}, indent=2))
        print(f"  wrote {path}")
        print(f"        {sidecar_path(path)}")
    check_sidecar(path, args.dataset, args.seed)

    if args.select is not None:
        payload = load(args.dataset, args.seed)
        recorded = {int(e["row"]): e["recorded"] for e in payload["pool"]}
        for r in selected_rows(payload["order"], args.select):
            print(f"  row {r:5d}  {recorded[r]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

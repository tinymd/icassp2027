"""Track complete/partial candidate featurization and common evaluable rows by store."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .. import config
from . import batches as dataset, featurize, splits


@dataclass
class Coverage:
    domain: str
    per_encoder: Dict[str, List[int]] = field(default_factory=dict)
    partial: Dict[str, List[int]] = field(default_factory=dict)
    common: List[int] = field(default_factory=list)
    unknown: Dict[str, int] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not any(self.unknown.values())

    def report(self, split: splits.Split) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        common = set(self.common)
        for name in sorted(self.per_encoder):
            ok = set(self.per_encoder[name])
            part = set(self.partial.get(name, ()))
            row: Dict[str, int] = {}
            for which in ("train", "val", "test"):
                rows = set(getattr(split, which))
                row[f"{which}_total"] = len(rows)
                row[f"{which}_lost"] = len(rows - ok)
                row[f"{which}_partial"] = len(rows & part)
                row[f"{which}_common"] = len(rows & common)
            out[name] = row
        return out

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"domain": self.domain, "per_encoder": self.per_encoder,
                       "partial": self.partial, "common": self.common,
                       "unknown": self.unknown}, f)

    @classmethod
    def load(cls, path: str) -> "Coverage":
        with open(path) as f:
            d = json.load(f)
        return cls(domain=d["domain"], per_encoder=d["per_encoder"],
                   partial=d["partial"], common=d["common"],
                   unknown=d.get("unknown", {}))


def _rows_for_store(data: dataset.DomainData, rows: Sequence[int],
                    store: featurize.FeatureStore):
    ok: List[int] = []
    partial: List[int] = []
    unknown = 0
    for r in rows:
        rec = data.record(int(r))
        good = 0
        for s in rec.candidates:
            if s in store.failures:
                continue
            good += 1
            if s not in store:
                unknown += 1
        if good:
            ok.append(int(r))
            if good < len(rec.candidates):
                partial.append(int(r))
    return ok, partial, unknown


def coverage_path(domain: str) -> str:
    return os.path.join(config.CACHE, "coverage", f"{domain}.json")


def build_coverage(domain: str, store_names: Sequence[str],
                   verbose: bool = True) -> Coverage:
    data = dataset.DomainData(domain, ambiguity="marginal")
    split = splits.get_split(domain)
    rows = sorted(set(split.train) | set(split.val) | set(split.test))

    cov = Coverage(domain=domain)
    common: Optional[set] = None
    for name in store_names:
        store = featurize.get_store(name)
        ok, partial, unknown = _rows_for_store(data, rows, store)
        cov.per_encoder[name] = ok
        cov.partial[name] = partial
        cov.unknown[name] = unknown
        common = set(ok) if common is None else (common & set(ok))
        if verbose:
            print(f"  {name:16s} scoreable {len(ok):6d}/{len(rows)}  "
                  f"partial-Z {len(partial):5d}  failed {len(store.failures):5d}  "
                  f"not-yet-cached {unknown}", flush=True)
    cov.common = sorted(common or ())
    if verbose:
        print(f"  {'COMMON':16s} {len(cov.common):6d}/{len(rows)} rows scoreable by all"
              f"{'  (PROVISIONAL: cache incomplete)' if not cov.complete else ''}",
              flush=True)
    return cov


def evaluable_rows(domain: str, store_names: Sequence[str],
                   rows: Optional[Sequence[int]] = None,
                   rebuild: bool = False) -> List[int]:
    common = get_coverage(domain, store_names, rebuild=rebuild).common
    if rows is None:
        return common
    keep = set(int(r) for r in rows)
    return [int(r) for r in common if int(r) in keep]


def get_coverage(domain: str, store_names: Sequence[str],
                 rebuild: bool = False, verbose: bool = False) -> Coverage:
    path = coverage_path(domain)
    if os.path.exists(path) and not rebuild:
        cov = Coverage.load(path)
        if set(cov.per_encoder) == set(store_names) and cov.complete:
            return cov
    cov = build_coverage(domain, store_names, verbose=verbose)
    if cov.complete:
        cov.save(path)
    else:
        print(f"[coverage] {domain}: feature caches incomplete "
              f"({ {k: v for k, v in cov.unknown.items() if v} }); using a "
              f"provisional set of {len(cov.common)} rows and not caching it.",
              flush=True)
    return cov

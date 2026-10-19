"""Warm ChiENN/MolKGNN 3D feature stores in workers and persist successful features."""

import argparse
import multiprocessing as mp
import time
from typing import List, Optional, Tuple

import torch

from ..dataset import featurize
from ..dataset import batches as D
from ..dataset.splits import get_split

_FN = None


def _init(store_kind: str) -> None:
    global _FN
    import logging

    logging.getLogger().setLevel(logging.ERROR)
    _FN = featurize.STORES[store_kind]().featurize_one


def _one(smiles: str) -> Tuple[str, Optional[object]]:
    try:
        return smiles, _FN(smiles)
    except Exception:
        return smiles, None


def _unshare(feat):
    if isinstance(feat, dict):
        return {k: (v.clone() if torch.is_tensor(v) else v)
                for k, v in feat.items()}
    for key, value in list(feat):
        if torch.is_tensor(value):
            feat[key] = value.clone()
    return feat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="chienn",
                    choices=sorted(k for k in featurize.STORES
                                   if k not in ("morgan", "morgan-chiral")),
                    help="which 3D feature store to warm")
    ap.add_argument("--workers", type=int, default=max(mp.cpu_count() // 2, 2))
    ap.add_argument("--domain", default="all", choices=["all", "odor_val200", "bace"])
    ap.add_argument("--chunksize", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()

    store = featurize.get_store(args.store)
    domains = ["odor_val200", "bace"] if args.domain == "all" else [args.domain]

    todo: List[str] = []
    for domain in domains:
        data = D.DomainData(domain, ambiguity="marginal")
        sp = get_split(domain)
        rows = sp.train + sp.val + sp.test
        want = data.all_candidate_smiles(rows) + [data.smiles[r] for r in rows]
        todo.extend(want)
    todo = [s for s in dict.fromkeys(todo) if s not in store and s not in store.failures]
    print(f"{len(todo)} configurations for store {args.store!r} "
          f"on {args.workers} workers", flush=True)
    if not todo:
        return 0

    t0, done, failed = time.time(), 0, 0
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(args.store,)) as pool:
        for smi, feat in pool.imap_unordered(_one, todo, chunksize=args.chunksize):
            store.put(smi, None if feat is None else _unshare(feat))
            done += 1
            failed += feat is None
            if done % 500 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(todo)}  {failed} failed  "
                      f"{done / el:.1f}/s  eta {(len(todo) - done) / (done / el) / 60:.1f} min",
                      flush=True)
            if done % args.save_every == 0:
                store.save()
    store.save()
    el = time.time() - t0
    print(f"done: {done} in {el / 60:.1f} min ({failed} failed, "
          f"{done / el:.1f}/s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

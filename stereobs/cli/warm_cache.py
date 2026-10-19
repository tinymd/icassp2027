"""Warm fingerprint and graph stores for retained domains and requested split rows."""

import argparse
import time

from ..dataset import batches as D
from ..dataset import featurize
from ..dataset.splits import get_split

ORDER = ["morgan", "morgan-chiral", "mpnnpom", "mpnnpom-stereo", "chienn"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="all", choices=["all", "odor_val200", "bace"])
    ap.add_argument("--store", default="all", choices=["all"] + ORDER)
    ap.add_argument("--rows", default="all",
                    choices=["all", "train", "val", "test", "eval"],
                    help="'eval' is val+test: enough to score a trained model.")
    args = ap.parse_args()

    domains = ["odor_val200", "bace"] if args.domain == "all" else [args.domain]
    stores = ORDER if args.store == "all" else [args.store]

    for domain in domains:
        data = D.DomainData(domain, ambiguity="marginal")
        sp = get_split(domain)
        rows = {
            "all": sp.train + sp.val + sp.test,
            "train": sp.train,
            "val": sp.val,
            "test": sp.test,
            "eval": sp.val + sp.test,
        }[args.rows]

        cands = data.all_candidate_smiles(rows)
        recorded = [data.smiles[r] for r in rows]
        smiles = list(dict.fromkeys(cands + recorded))
        print(f"\n=== {domain}: {len(rows)} rows -> {len(cands)} candidates "
              f"+ {len(set(recorded) - set(cands))} recorded-only "
              f"= {len(smiles)} distinct strings", flush=True)

        for kind in stores:
            t0 = time.time()
            try:
                store = featurize.get_store(kind)
            except Exception as e:
                print(f"  [{kind}] unavailable: {type(e).__name__}: {e}")
                continue
            n_have = sum(1 for s in smiles if s in store)
            print(f"  [{kind}] {n_have}/{len(smiles)} already cached", flush=True)
            stats = store.warm(smiles, label=f"/{domain}")
            dt = time.time() - t0
            print(f"  [{kind}] +{stats['requested']} in {dt:.1f}s "
                  f"({stats['failed']} failed, {stats['cached']} total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

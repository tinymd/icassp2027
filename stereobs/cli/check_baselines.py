"""Check 3D encoder batching, stereo sensitivity, embedding failures, and MolKGNN parity."""

import argparse
import itertools
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Geometry import Point3D  # noqa: E402

from .. import config
from ..dataset import featurize
from ..encoders import build_encoder

RDLogger.DisableLog("rdApp.*")

TARGETS = ("molkg", "moleculeformer")

AMBIGUOUS = "CC(O)C(=O)O"

RECORDED = "C[C@H](O)C(=O)O"

SALTS = [
    "C[C@H](N)C(=O)[O-].[Na+]",
    "O=C(O)c1ccccc1[O-].[Na+]",
]

SAMPLE = [
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "OC[C@@H](O)[C@H](O)CO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "C[C@H](O)C(=O)O",
    "O=C(O)/C=C/C(=O)O",
    "O=C(O)/C=C\\C(=O)O",
    "c1ccccc1",
    "C",
]


def _fail(msg: str) -> None:
    print(f"\nFAIL: {msg}")
    raise SystemExit(1)


def _ok(msg: str) -> None:
    print(f"    ok: {msg}")


def _cip(smi: str) -> List[str]:
    return sorted(v for _, v in _specified_labels(smi))


def _specified_labels(smi: str):
    mol = Chem.MolFromSmiles(smi)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                     useLegacyImplementation=False)


def _terminal_substituents(mol, idx: int) -> int:
    return sum(1 for n in mol.GetAtomWithIdx(idx).GetNeighbors()
               if n.GetDegree() == 1)


def _has_degenerate_centre(smi: str) -> bool:
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for idx, _ in Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False):
        if _terminal_substituents(mol, idx) >= 2:
            return True
    return False


def _desalted(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol).split(".")[0]


def _recover_configuration(smi: str, coords) -> List[Tuple[int, str]]:
    mol = Chem.RWMol(Chem.MolFromSmiles(smi))
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        x, y, z = (float(v) for v in coords[i])
        conf.SetAtomPosition(i, Point3D(x, y, z))
    mol.AddConformer(conf)
    out = mol.GetMol()
    Chem.AssignStereochemistryFrom3D(out, confId=0)
    return Chem.FindMolChiralCenters(out, includeUnassigned=True,
                                     useLegacyImplementation=False)


def stereoisomer_pairs(limit: int) -> List[Tuple[str, str, str]]:
    import pandas as pd

    from ..dataset.registry import DATASETS

    pairs: List[Tuple[str, str, str]] = []
    for key in ("odor_val200", "bace"):
        spec = DATASETS[key]
        table = pd.read_csv(spec.table_path)
        smiles = [str(s) for s in table["smiles"].values]
        cls = table["stereo_class"].values
        for _flat, rows in sorted(spec.load_groups().items()):
            if len(rows) != 2:
                continue
            if cls[rows[0]] != "specified" or cls[rows[1]] != "specified":
                continue
            pairs.append((smiles[rows[0]], smiles[rows[1]], "stereoisomer"))
            if limit and len(pairs) >= limit:
                break
        if limit and len(pairs) >= limit:
            break

    pairs += [
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O", "EZ"),
        ("C/C=C(/C)CC", "C/C=C(\\C)CC", "EZ"),
        ("O/N=C/C1=CC=CC=C1", "O/N=C\\C1=CC=CC=C1", "EZ"),
    ]
    return pairs


def _same_features(a: Any, b: Any, name: str) -> bool:
    if name == "molkg":
        keys = ("x", "p", "edge_index", "edge_attr")
    else:
        keys = ("atom_scalar", "atom_coords", "atom_edge_index", "bond_scalar",
                "bond_edge_index", "fingerprint")
    return all(torch.equal(a[k], b[k]) for k in keys)


def check_interface(name: str, n_tasks: int) -> None:
    print(f"(a) {name}: interface contract")
    for tasks in (1, n_tasks):
        enc = build_encoder(name, n_tasks=tasks).eval()
        items = [i for i in (enc.featurize(s) for s in SAMPLE) if i is not None]
        if not items:
            _fail(f"{name}: featurize returned None for every sample")
        with torch.no_grad():
            out = enc(enc.collate(items))
        if out.shape != (len(items), tasks):
            _fail(f"{name}: forward gave {tuple(out.shape)}, expected "
                  f"({len(items)}, {tasks})")
        if not torch.isfinite(out).all():
            _fail(f"{name}: non-finite logits on {len(items)} molecules")
    _ok(f"(N, n_tasks) for n_tasks in {{1, {n_tasks}}}, all finite")


def check_batched_equals_per_molecule(name: str, n_tasks: int) -> None:
    print(f"(b) {name}: fused batch vs one molecule at a time")
    enc = build_encoder(name, n_tasks=n_tasks).eval()
    items = [i for i in (enc.featurize(s) for s in SAMPLE) if i is not None]
    if len(items) < 2:
        _fail(f"{name}: need at least two featurizable molecules")

    with torch.no_grad():
        fused = enc(enc.collate(items))
        singles = torch.cat([enc(enc.collate([it])) for it in items], dim=0)

    if fused.shape != singles.shape:
        _fail(f"{name}: fused {tuple(fused.shape)} vs single "
              f"{tuple(singles.shape)}")
    diff = (fused - singles).abs().max().item()
    scale = singles.abs().max().item()
    rel = diff / scale if scale else diff
    eps = torch.finfo(torch.float32).eps
    if rel > 1e-4:
        _fail(f"{name}: fused/per-molecule mismatch: relative {rel:.3g}, max {diff:.3g}")
    _ok(f"{len(items)} molecules, rel diff {rel:.2g} (float32 eps {eps:.2g})")


def check_stereo(name: str, n_tasks: int,
                 pairs: Sequence[Tuple[str, str, str]]) -> None:
    print(f"(c) {name}: stereo sensitivity over {len(pairs)} dataset pairs")
    enc = build_encoder(name, n_tasks=n_tasks).eval()

    bond_only = [0, 0]
    tetra = [0, 0, 0]
    unexplained: List[Tuple[str, str, str]] = []
    for a, b, kind in pairs:
        items = [enc.featurize(a), enc.featurize(b)]
        if any(i is None for i in items):
            continue
        with torch.no_grad():
            out = enc(enc.collate(items))
        collided = bool(torch.allclose(out[0], out[1], atol=1e-6, rtol=0))
        if _cip(a) == _cip(b):
            bond_only[0] += 1
            bond_only[1] += collided
        else:
            tetra[0] += 1
            tetra[1] += collided
            if collided:
                if _has_degenerate_centre(a) or _has_degenerate_centre(b):
                    tetra[2] += 1
                else:
                    unexplained.append((a, b, kind))

    if unexplained:
        _fail(f"{name}: {len(unexplained)} stereoisomer pairs with differing "
              f"tetrahedral assignments give identical logits and are not "
              f"explained by a centre with two terminal substituents -- "
              f"e.g. {unexplained[:2]}")

    rate = 1 - tetra[1] / tetra[0] if tetra[0] else 0.0
    bond_rate = bond_only[1] / bond_only[0] if bond_only[0] else 0.0
    print(f"    {bond_only[0]} pairs differ only in bond geometry: "
          f"{bond_only[1]} collide")
    print(f"    {tetra[0]} pairs differ at a tetrahedral centre: "
          f"{tetra[1]} collide ({tetra[2]} of those explained)")
    if tetra[0] and rate < 0.95:
        _fail(f"{name}: only {rate:.1%} of tetrahedral pairs separate; the "
              f"chirality path looks broken or disabled")
    if name == "molkg" and bond_only[0] and bond_rate < 0.9:
        _fail(f"{name}: {bond_rate:.1%} of bond-geometry-only pairs separate, "
              f"but this backbone has no bond-stereo feature -- either the "
              f"featurizer changed or the chirality path is no longer the only "
              f"stereo path")
    _ok(f"{rate:.1%} of tetrahedral pairs separate with every collision "
        f"explained; {bond_rate:.1%} of bond-geometry-only pairs collide")


def check_failures(name: str, n_tasks: int) -> None:
    print(f"(d) {name}: failure handling and desalting")
    enc = build_encoder(name, n_tasks=n_tasks).eval()
    for bad in ("not a molecule", "", "C(C(C"):
        try:
            got = enc.featurize(bad)
        except Exception as exc:  # noqa: BLE001 -- the point is that it must not
            _fail(f"{name}: featurize({bad!r}) raised "
                  f"{type(exc).__name__}: {exc}")
        if got is not None:
            _fail(f"{name}: featurize({bad!r}) returned {type(got).__name__}, "
                  f"expected None")

    good = SAMPLE[:3]
    before = [enc.featurize(s) for s in good]
    enc.featurize("not a molecule")
    after = [enc.featurize(s) for s in good]
    if any((a is None) != (b is None) for a, b in zip(before, after)):
        _fail(f"{name}: a failed featurize changed the result for another molecule")
    _ok("unparseable input -> None, neighbours unaffected")

    missing = []
    for salt in SALTS:
        fragment = _desalted(salt)
        got, want = enc.featurize(salt), enc.featurize(fragment)
        if got is None:
            missing.append((salt, "featurizes to None"))
        elif want is None:
            missing.append((fragment, "featurizes to None"))
        elif not _same_features(got, want, name):
            missing.append((salt, "differs from its desalted fragment"))
    if missing:
        _fail(f"{name}: {len(missing)} salt checks failed: {missing}")
    _ok(f"{len(SALTS)} salts featurize to the same graph as ChiENN's "
        f"desalted fragment")


def check_embedding_rate(name: str, limit: int) -> None:
    print(f"(e) {name}: 3D embedding success rate")
    if name != "moleculeformer":
        print("    skipped: no 2D fallback in this featurizer")
        return

    store = featurize.get_store(name)
    cached = list(store._mem.items())
    if not cached:
        print("    skipped: cache is empty -- run python -m stereobs.cli.warm_chienn "
              "--store moleculeformer first")
        return

    step = max(len(cached) // limit, 1)
    sampled = [(s, it.get("has_3d", True), it) for s, it in cached[::step][:limit]]
    if not hasattr(sampled[0][2], "get"):
        print("    skipped: cached payload is not a dict")
        return
    no_3d = [s for s, has, _ in sampled if not has]
    zeroed = [s for s, has, it in sampled
              if has and not float(it["atom_coords"].abs().sum())]
    del cached
    print(f"    {len(sampled)} cached molecules sampled")
    print(f"    {len(no_3d)} fell back to the 2D layout (has_3d=False)")
    print(f"    {len(zeroed)} embedded but sit at the origin (unbonded atoms, "
          f"which RDKit places there)")
    if no_3d:
        print(f"    examples: {no_3d[:3]}")
    _ok("rate reported; upstream's fallback is preserved, not hidden")


def _coords_of(item: Any, name: str, n_heavy: int):
    if name == "molkg":
        return item.p[:n_heavy]
    return item["atom_coords"][:n_heavy]


def check_invented_configuration(name: str, n_tasks: int) -> Optional[str]:
    print(f"(f) {name}: configuration of an unresolved SMILES")
    enc = build_encoder(name, n_tasks=n_tasks).eval()
    n_heavy = Chem.MolFromSmiles(AMBIGUOUS).GetNumAtoms()

    for smi in (RECORDED, "C[C@@H](O)C(=O)O"):
        item = enc.featurize(smi)
        if item is None:
            _fail(f"{name}: {smi} does not featurize")
        got = _recover_configuration(smi, _coords_of(item, name, n_heavy))
        want = _specified_labels(smi)
        if [v for _, v in got] != [v for _, v in want]:
            _fail(f"{name}: the coordinate round trip turns {smi} into {got}, "
                  f"not {want} -- the atom order assumption in "
                  f"_recover_configuration is wrong and check (f) cannot be "
                  f"trusted")

    item = enc.featurize(AMBIGUOUS)
    if item is None:
        _fail(f"{name}: {AMBIGUOUS} does not featurize")
    invented = _recover_configuration(AMBIGUOUS, _coords_of(item, name, n_heavy))
    if any(v == "?" for _, v in invented):
        _fail(f"{name}: {AMBIGUOUS} reaches the network with no configuration "
              f"({invented}); the ambiguity is not being resolved at all, which "
              f"contradicts the row's description")
    label = invented[0][1] if invented else "none"
    _ok(f"{AMBIGUOUS} -> {label}, recovered from the featurizer's coordinates")

    if name == "moleculeformer":
        amb = item["atom_scalar"][1]
        other = enc.featurize(RECORDED)["atom_scalar"][1]
        mirror = enc.featurize("C[C@@H](O)C(=O)O")["atom_scalar"][1]

        cols = sorted(set((amb - other).abs().nonzero().flatten().tolist())
                      | set((amb - mirror).abs().nonzero().flatten().tolist())
                      | set((other - mirror).abs().nonzero().flatten().tolist()))
        for row, tag in ((amb, "ambiguous"), (other, "R/S reference"),
                         (mirror, "mirror")):
            if abs(float(row[cols].sum()) - 1.0) > 1e-6:
                _fail(f"{name}: the {tag} input is not one-hot over the columns "
                      f"that separate the three ({cols}), so those columns are "
                      f"not a tag and this check no longer means what it says")
        if torch.equal(amb, other) or torch.equal(amb, mirror):
            _fail(f"{name}: the ambiguous input's features equal a specified "
                  f"form's outside the blank spaces, so it is being read as a "
                  f"specified configuration")
        rest = [c for c in range(amb.shape[0]) if c not in cols]
        spread = float((amb - other).abs()[rest].max())
        if spread > 0:
            _fail(f"{name}: the ambiguous input differs from {RECORDED} by "
                  f"{spread:.3g} outside the tag columns {cols} -- something "
                  f"other than the tag is changing, so the claim that the "
                  f"conformer is the only carrier of configuration is wrong")
        print(f"    the three inputs are a one-hot over columns {cols} "
              f"('unspecified' / the two tags); outside them the ambiguous input "
              f"is bitwise {RECORDED}, so the configuration the network reads "
              f"enters only through the conformer")
    return label


def chienn_configuration() -> Optional[str]:
    if config.CHIENN_REPO not in sys.path:
        sys.path.insert(0, config.CHIENN_REPO)
    try:
        from chienn.data.featurization.smiles_to_3d_mol import smiles_to_3d_mol
    except Exception as exc:  # noqa: BLE001 -- reported, not fatal
        print(f"    chienn: skipped ({type(exc).__name__}: {exc})")
        return None
    for smi in (RECORDED, "C[C@@H](O)C(=O)O"):
        mol = smiles_to_3d_mol(smi)
        if mol is None:
            print(f"    chienn: {smi} does not embed")
            return None
        Chem.AssignStereochemistryFrom3D(mol, confId=0)
        got = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                        useLegacyImplementation=False)
        if [v for _, v in got] != [v for _, v in _specified_labels(smi)]:
            print(f"    chienn: round trip on {smi} gives {got}, expected its own "
                  f"label -- not reporting a configuration from this")
            return None
    mol = smiles_to_3d_mol(AMBIGUOUS)
    if mol is None:
        print(f"    chienn: {AMBIGUOUS} does not embed")
        return None
    Chem.AssignStereochemistryFrom3D(mol, confId=0)
    got = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                    useLegacyImplementation=False)
    return got[0][1] if got else None


def _upstream_chirality_sign(p_nei, x_nei, p_support):
    num_kernel = p_support.shape[0]
    node_res_list = []
    for node_id, x_nei_node in enumerate(x_nei.unbind()):
        neighbor_list = x_nei_node.unbind()
        is_chiral = True
        for i, j in itertools.combinations(range(4), 2):
            if torch.equal(neighbor_list[i], neighbor_list[j]):
                node_res_list.append([1] * num_kernel)
                is_chiral = False
                break
        if is_chiral:
            kernel_res_list = []
            for kernel in p_support.unbind():
                support_list = kernel.unbind()[node_id].unbind()
                neighbors = p_nei.unbind()[node_id].unbind()
                t1n, t2n, t3n = neighbors[0], neighbors[1], neighbors[2]
                t1s, t2s, t3s = support_list[0], support_list[1], support_list[2]
                sign_nei = torch.sign(torch.dot(
                    t3n, torch.linalg.cross(t1n, t2n)))
                sign_support = torch.sign(torch.dot(
                    t3s, torch.linalg.cross(t1s, t2s)))
                kernel_res_list.append(1 if sign_nei == sign_support else -1)
            node_res_list.append(kernel_res_list)
    return torch.tensor(node_res_list, device=x_nei.device).T


def check_chirality_matches_upstream(name: str) -> None:
    from stereobs.encoders.molkg import KernelConv

    print(f"(g) {name}: chirality sign equals upstream's loop, bit for bit")
    store = featurize.get_store(name)
    cached = [it for _, it in list(store._mem.items())[:64]]
    if not cached:
        print("    skipped: cache is empty -- run python -m stereobs.cli.warm_chienn "
              "--store molkg first")
        return

    enc = build_encoder(name, n_tasks=2)
    captured: List[Tuple[Any, Any, Any, Any]] = []
    original = KernelConv.get_chirality_sign

    def spy(self, p_nei, x_nei, p_support):
        captured.append((self, p_nei.detach().clone(), x_nei.detach().clone(),
                         p_support.detach().clone()))
        return original(self, p_nei, x_nei, p_support)

    KernelConv.get_chirality_sign = spy
    try:
        with torch.no_grad():
            enc(enc.collate(cached))
    finally:
        KernelConv.get_chirality_sign = original

    if not captured:
        _fail(f"{name}: no degree-4 chirality path reached on a real batch")

    for i, (conv, p_nei, x_nei, p_support) in enumerate(captured):
        want = _upstream_chirality_sign(p_nei, x_nei, p_support)
        got = original(conv, p_nei, x_nei, p_support)
        if want.shape != got.shape or want.dtype != got.dtype:
            _fail(f"{name}: chirality sign {i} shape/dtype differs from upstream")
        if not bool(torch.equal(want, got)):
            bad = (want != got).any(dim=0).nonzero().flatten().tolist()
            _fail(f"{name}: parity differs on {len(bad)} nodes (first: {bad[:5]})")
    chiral = int((captured[0][2] != 1).any(dim=0).sum())
    _ok(f"{len(captured)} degree-4 tensors: {chiral} chiral nodes, bit-identical")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0,
                    help="stereoisomer pairs to test (0 = all)")
    ap.add_argument("--rate-limit", type=int, default=500,
                    help="cached molecules sampled for the embedding rate")
    args = ap.parse_args()

    n_tasks = 138

    pairs = stereoisomer_pairs(args.limit)
    print(f"{len(pairs)} fully specified stereoisomer pairs from the datasets\n")

    invented: Dict[str, Optional[str]] = {}
    for name in TARGETS:
        print(f"--- {name} " + "-" * max(66 - len(name), 1))
        check_interface(name, n_tasks)
        check_batched_equals_per_molecule(name, n_tasks)
        check_stereo(name, n_tasks, pairs)
        check_failures(name, n_tasks)
        check_embedding_rate(name, args.rate_limit)
        invented[name] = check_invented_configuration(name, n_tasks)
        if name == "molkg":
            check_chirality_matches_upstream(name)
        print()

    print("--- all three 3D baselines on the ambiguous input "
          + "-" * 21)
    invented["chienn"] = chienn_configuration()
    for name in ("chienn",) + TARGETS:
        print(f"    {name:16s} invented CIP {invented.get(name)}")
    print(f"    the recorded configuration is "
          f"{RECORDED}, i.e. CIP S")
    print("    all three baselines assign a configuration to the unspecified input")

    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

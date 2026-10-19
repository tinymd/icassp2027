"""Fit Morgan fingerprint forests, including molecule-group bootstrap for SLA EM."""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from .base import Encoder

RDLogger.DisableLog("rdApp.*")


class GroupBootstrapForest:

    def __init__(self, estimators: List[Any]):
        self.estimators_ = estimators

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([t.predict_proba(X) for t in self.estimators_], axis=0)


def _molecule_class_weight(
    y: np.ndarray, sample_weight: np.ndarray
) -> Dict[int, float]:
    w = np.asarray(sample_weight, dtype=np.float64)
    pos = float(w[y == 1].sum())
    neg = float(w[y == 0].sum())


    return {0: (pos + neg) / (2.0 * neg), 1: (pos + neg) / (2.0 * pos)}


def _group_bootstrap_trees(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    groups: np.ndarray,
    *,
    n_estimators: int,
    n_jobs: int,
    seed: int,
    task: int,
    keep_frac: float,
    class_weight_unit: str,
) -> List[Any]:
    from joblib import Parallel, delayed
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.utils.class_weight import compute_sample_weight

    _, inv = np.unique(groups, return_inverse=True)
    n_groups = int(inv.max()) + 1


    base = RandomForestClassifier(
        n_estimators=n_estimators,
        n_jobs=n_jobs,
        random_state=seed,
        class_weight="balanced_subsample",
        bootstrap=False,
    )
    base.fit(X, y, sample_weight=sample_weight)
    seeds = [int(t.random_state) for t in base.estimators_]
    template = base.estimators_[0]


    if class_weight_unit == "molecule":
        cw: Any = _molecule_class_weight(y, sample_weight)
    elif class_weight_unit == "row":
        cw = "balanced"
    else:
        raise ValueError(
            f"`class_weight_unit={class_weight_unit!r}` is not a unit: the class "
            f"balance is counted either over rows (`'row'`) or over molecules "
            f"(`'molecule'`), and there is no third thing it could be counted "
            f"over.")
    w = sample_weight * compute_sample_weight(cw, y)

    if isinstance(keep_frac, bool) or not np.isfinite(keep_frac) \
            or not 0.0 < float(keep_frac) <= 1.0:
        raise ValueError(
            f"`keep_frac={keep_frac!r}` is not a fraction: it is the share of "
            f"the {n_groups} molecules each tree is fit on, so it is in (0, 1] "
            f"-- 0 keeps nothing and above 1 asks for molecules that are not "
            f"there.")
    n_keep = int(round(float(keep_frac) * n_groups))
    if n_keep < 1:
        raise ValueError(
            f"`keep_frac={keep_frac}` of {n_groups} molecules keeps {n_keep}, "
            f"so every tree would be fit on an all-zero weight vector and "
            f"sklearn would refuse it. The draw of a resample is not allowed to "
            f"be the empty set.")

    rng = np.random.RandomState([int(seed), int(task)])
    draws: List[np.ndarray] = []
    for _ in range(n_estimators):
        c = np.zeros(n_groups, dtype=np.float64)
        c[rng.choice(n_groups, n_keep, replace=False)] = 1.0
        draws.append(c)

    def one(i: int) -> Any:
        tree = clone(template)
        tree.set_params(random_state=seeds[i])
        tree.fit(X, y, sample_weight=w * draws[i][inv])
        return tree

    return Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(one)(i) for i in range(n_estimators))


class MorganRFEncoder(Encoder):

    is_torch = False


    is_em = False

    def __init__(
        self,
        n_tasks: int,
        use_chirality: bool = False,
        n_bits: int = 2048,
        radius: int = 2,
        n_estimators: int = 500,
        n_jobs: int = 8,
        seed: int = 0,
        bootstrap: bool = True,
    ):
        self.n_tasks = n_tasks
        self.use_chirality = use_chirality
        self.stereo_sensitive = use_chirality
        self.n_bits = n_bits
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.seed = seed
        self.bootstrap = bootstrap
        self._gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=n_bits, includeChirality=use_chirality
        )
        self.models: List[Any] = []

    def featurize(self, smiles: str) -> Optional[np.ndarray]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return np.asarray(self._gen.GetFingerprintAsNumPy(mol), dtype=np.float32)

    def collate(self, items: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack(items)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mask: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        keep_frac: Optional[float] = None,
        class_weight_unit: str = "row",
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        if class_weight_unit not in ("row", "molecule"):
            raise ValueError(
                f"`class_weight_unit={class_weight_unit!r}` is not a unit: the "
                f"class balance is counted either over rows (`'row'`) or over "
                f"molecules (`'molecule'`), and there is no third thing it could "
                f"be counted over.")

        if groups is not None:
            if self.bootstrap:
                raise ValueError(
                    "fit(groups=...) draws its own resample per molecule, so it "
                    "cannot be combined with `bootstrap=True`: sklearn's draw is "
                    "per row, and two resamples at two different units is not a "
                    "setting this encoder has a meaning for. Only `morgan_rf_em` "
                    "is built for this.")
            groups = np.asarray(groups)
            if groups.shape[0] != len(X):
                raise ValueError(
                    f"`groups` has {groups.shape[0]} entries for {len(X)} fit "
                    f"rows; it is one id per *row*, not per molecule.")
            if keep_frac is None:
                raise ValueError(
                    "fit(groups=...) needs `keep_frac`: how many molecules each "
                    "tree keeps *is* the resample, so there is no default here "
                    "that is not a choice this function should not be making -- "
                    "1.0 would quietly refit `fp-rf-em`, and any other number "
                    "would be a measurement wearing a default's clothes. Pass "
                    "the row's `extra['em_keep_frac']`.")
        elif keep_frac is not None:
            raise ValueError(
                f"`keep_frac={keep_frac!r}` was given without `groups`: the "
                f"fraction only sizes the per-molecule draw, and the stock "
                f"`bootstrap={self.bootstrap}` path draws for itself. Accepting "
                f"it here would be a knob that reads as wired and is not.")

        self.models = []
        for t in range(self.n_tasks):
            keep = np.ones(len(X), dtype=bool) if mask is None else mask[:, t].astype(bool)
            yt = y[keep, t]
            if keep.sum() == 0 or len(np.unique(yt)) < 2:
                self.models.append(float(yt.mean()) if len(yt) else 0.0)
                continue
            w = (None if sample_weight is None
                 else np.asarray(sample_weight, dtype=np.float64)[keep])


            if class_weight_unit == "molecule" and w is None:
                raise ValueError(
                    "`class_weight_unit='molecule'` counts a class by the sum of "
                    "the fit weights over it, which is the number of molecules "
                    "in it only because the EM weights sum to 1 per molecule -- "
                    "and this fit was given no weights, so there is no such sum "
                    "to count and no molecule structure to count it in.")
            if groups is not None:
                self.models.append(GroupBootstrapForest(_group_bootstrap_trees(
                    X[keep], yt,
                    np.ones(int(keep.sum())) if w is None else w,
                    groups[keep],
                    n_estimators=self.n_estimators, n_jobs=self.n_jobs,
                    seed=self.seed, task=t, keep_frac=float(keep_frac),
                    class_weight_unit=class_weight_unit)))
                continue


            cw: Any = ("balanced_subsample" if class_weight_unit == "row"
                       else _molecule_class_weight(yt, w))
            rf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                n_jobs=self.n_jobs,
                random_state=self.seed,
                class_weight=cw,
                bootstrap=self.bootstrap,
            )
            if w is None:
                rf.fit(X[keep], yt)
            else:
                rf.fit(X[keep], yt, sample_weight=w)
            self.models.append(rf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), self.n_tasks), dtype=np.float64)
        for t, m in enumerate(self.models):
            if isinstance(m, float):
                out[:, t] = m
            else:
                out[:, t] = m.predict_proba(X)[:, 1]
        return out

    def forward(self, batch: np.ndarray) -> np.ndarray:
        p = np.clip(self.predict_proba(batch), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


class MorganRFEMEncoder(MorganRFEncoder):

    is_em = True

    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["bootstrap"] = False
        super().__init__(*args, **kwargs)


        self.stereo_sensitive = True

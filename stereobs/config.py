"""Configuration for the finalized BACE and odor_val200 experiments."""

import os
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

SEED = 20270912
N_REPEATS = 5
SEEDS: Tuple[int, ...] = tuple(SEED + i for i in range(N_REPEATS))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPOS, RUNS, CACHE = (os.path.join(ROOT, name) for name in ("repos", "runs", "cache"))
CHIENN_REPO = os.path.join(REPOS, "chienn")


@dataclass(frozen=True)
class DomainConfig:
    key: str
    task_type: str
    n_tasks: int
    primary_metric: str
    exact_marginalization_feasible: bool

    def run_dir(self, model: str, seed: Optional[int] = None) -> str:
        path = os.path.join(RUNS, self.key, model)
        return path if seed is None else os.path.join(path, f"seed{seed}")

DOMAINS = {
    "odor_val200": DomainConfig("odor_val200", "multilabel", 32, "macro_auc", False),
    "bace": DomainConfig("bace", "binary", 1, "roc_auc", True),
}
TEST_FRAC, VAL_FRAC, SPLIT_UNIT, MIN_DIAGNOSTIC_GROUPS = 0.20, 0.15, "skeleton", 8
SPLIT_TARGET_ACHIRAL: Dict[str, Optional[float]] = {"odor_val200": 0.40, "bace": None}
SPLIT_TEST_FRAC: Dict[str, Optional[float]] = {"odor_val200": None}
SPLIT_VAL_FRAC: Dict[str, Optional[float]] = {"odor_val200": None}
SPLIT_SEED = SEED
SPLIT_VERSION = {"odor_val200": 5, "bace": 4}
CORRUPTION_VERSION = 1
CONFIG_DROP_RATES = (0.15, 0.30, 0.45, 0.60, 0.75, 0.90)


@dataclass(frozen=True)
class ModelConfig:
    key: str
    encoder: str
    ambiguity: str
    domains: Tuple[str, ...] = ("odor_val200", "bace")
    encoder_kwargs: Dict[str, Any] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    lr_anneal: bool = True
    lr_end: float = 1e-4
    weight_decay: float = 0.0
    dropout: Optional[float] = None
    patience: int = 12
    selection_start: int = 10
    anchor_weight: float = 1.0
    posterior_tau: bool = False
    posterior_tau_start: float = 5.0
    posterior_tau_end: float = 1.0
    posterior_tau_ramp_frac: float = 0.3
    posterior_tau_dwell_frac: float = 0.3
    posterior_tau_end_frac: float = 0.3
    grad_clip: float = 5.0
    extra: Dict[str, Any] = field(default_factory=dict)


def _model(key: str, encoder: str, ambiguity: str = "flatten", **kwargs: Any) -> ModelConfig:
    return ModelConfig(key, encoder, ambiguity, **kwargs)


# Preserve the archived SLA-specific stereo-channel schedule. Controls expose
# their stereo inputs from the start, as in the original experiments.
DMPNN_SLA_KWARGS = {"stereo_beta_warm_epochs": 6, "stereo_beta_ramp_epochs": 6}

MODELS: Dict[str, ModelConfig] = {
    "fp-rf": _model("fp-rf", "morgan_rf"),
    "fp-rf-em-gb": _model("fp-rf-em-gb", "morgan_rf_em", "marginal"),
    "dmpnn": _model("dmpnn", "dmpnn"),
    "chienn-recipe-do10-wd05": _model("chienn-recipe-do10-wd05", "chienn"),
    "chienn-recipe-ez-do10-wd05": _model("chienn-recipe-ez-do10-wd05", "chienn_ez"),
    "ours-chienn-ez-early-off-epi-qt-do10-wd05": _model("ours-chienn-ez-early-off-epi-qt-do10-wd05", "chienn_ez", "marginal"),
    "dmpnn-stereo-recipe-do10-wd05": _model("dmpnn-stereo-recipe-do10-wd05", "dmpnn_stereo"),
    "ours-dmpnn-bramp-early-off-epi-qt-do10-wd05": _model("ours-dmpnn-bramp-early-off-epi-qt-do10-wd05", "dmpnn_stereo", "marginal", encoder_kwargs=dict(DMPNN_SLA_KWARGS)),
    "molkg-recipe-do10-wd05": _model("molkg-recipe-do10-wd05", "molkg"),
    "ours-molkg-early-off-epi-qt-do10-wd05": _model("ours-molkg-early-off-epi-qt-do10-wd05", "molkg", "marginal"),
    "chienn-recipe-ez-do10-wd05-e100": _model("chienn-recipe-ez-do10-wd05-e100", "chienn_ez"),
    "ours-chienn-ez-early-off-epi-qt-do10-wd05-e100-tau10": _model("ours-chienn-ez-early-off-epi-qt-do10-wd05-e100-tau10", "chienn_ez", "marginal"),
    "molkg-recipe-do10-wd05-e100": _model("molkg-recipe-do10-wd05-e100", "molkg"),
    "ours-molkg-early-off-epi-qt-do10-wd05-e100-tau10": _model("ours-molkg-early-off-epi-qt-do10-wd05-e100-tau10", "molkg", "marginal"),
}
CONFIG_DROP: Dict[str, ModelConfig] = {}
for rate in CONFIG_DROP_RATES:
    suffix = f"cdrop{int(rate * 100):02d}"
    control = f"dmpnn-stereo-recipe-do10-wd05-{suffix}"
    ours = f"ours-dmpnn-bramp-early-off-epi-qt-do10-wd05-{suffix}"
    CONFIG_DROP[control] = _model(control, "dmpnn_stereo")
    CONFIG_DROP[ours] = _model(
        ours, "dmpnn_stereo", "marginal",
        encoder_kwargs=dict(DMPNN_SLA_KWARGS),
    )

TRAIN = TrainConfig()
# Forests use RF/EM-specific optimization rather than neural-network schedules.
TRAIN_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "fp-rf-em-gb": {"posterior_tau_start": 6.0, "posterior_tau_ramp_frac": 0.25, "posterior_tau_dwell_frac": 0.25, "posterior_tau_end_frac": 0.25, "extra": {"em_rounds": 30, "em_group_bootstrap": True, "em_keep_frac": 0.95, "em_rel_tol": 1e-4, "em_rel_patience": 2, "sample_anchor_weight": 1.0, "em_class_weight": "molecule"}},
}

# Recipes are selected by dataset, never inferred from historical model names.
DOMAIN_TRAIN_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "bace": dict(epochs=60, batch_size=64, lr=1e-3, lr_anneal=True, lr_end=1e-4,
                 weight_decay=0.05, dropout=0.1, patience=12, selection_start=10,
                 posterior_tau_start=5.0, posterior_tau_end=1.0,
                 posterior_tau_ramp_frac=0.25, posterior_tau_dwell_frac=0.25,
                 posterior_tau_end_frac=0.25),
    "odor_val200": dict(epochs=100, batch_size=64, lr=1e-3, lr_anneal=True, lr_end=5e-5,
                        weight_decay=0.05, dropout=0.1, patience=20, selection_start=10,
                        posterior_tau_start=10.0, posterior_tau_end=1.0,
                        posterior_tau_ramp_frac=0.5, posterior_tau_dwell_frac=0.5,
                        posterior_tau_end_frac=0.5),
}


def train_overrides_for(model_key: str, domain_key: str) -> Dict[str, Any]:
    mc = model(model_key)
    domain(domain_key)
    if mc.encoder in ("morgan_rf", "morgan_rf_em"):
        return deepcopy(TRAIN_OVERRIDES.get(model_key, {}))
    out = deepcopy(DOMAIN_TRAIN_OVERRIDES[domain_key])
    if mc.encoder == "molkg":
        out["batch_size"] = 32
    out["posterior_tau"] = mc.ambiguity == "marginal"
    extra: Dict[str, Any] = {}
    if out["posterior_tau"]:
        extra.update(posterior_start_epoch=5, q_tau_origin="first-on-epoch")
    if model_key in CONFIG_DROP:
        if domain_key != "bace":
            raise ValueError("configuration-drop recipes are defined only for bace")
        extra.update(config_drop=int(model_key.rsplit("cdrop", 1)[1]) / 100,
                     config_drop_version=CORRUPTION_VERSION)
    out["extra"] = extra
    return out


def train_for(model_key: str, domain_key: str) -> TrainConfig:
    return replace(TRAIN, **train_overrides_for(model_key, domain_key))


def all_model_keys() -> List[str]:
    return [*MODELS, *CONFIG_DROP]


def model(key: str) -> ModelConfig:
    try:
        return MODELS.get(key) or CONFIG_DROP[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; known: {all_model_keys()}") from None


def model_settings(key: str) -> Dict[str, Any]:
    """JSON-compatible model configuration, including encoder schedules."""
    settings = asdict(model(key))
    settings["domains"] = list(settings["domains"])
    return settings


def domain(key: str) -> DomainConfig:
    try:
        return DOMAINS[key]
    except KeyError:
        raise KeyError(f"unknown domain {key!r}; known: {sorted(DOMAINS)}") from None


def split_version(domain_key: str) -> int:
    try:
        return SPLIT_VERSION[domain_key]
    except KeyError:
        raise KeyError(f"no split version for {domain_key!r}; known: {sorted(SPLIT_VERSION)}") from None


def ensure_dirs(*paths: str) -> None:
    for path in paths:
        os.makedirs(path, exist_ok=True)

"""Read the paper's five-seed experiment cells without importing training code."""

import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(20270912, 20270917))
CONTROL = "dmpnn-stereo-recipe-do10-wd05"
SLA = "ours-dmpnn-bramp-early-off-epi-qt-do10-wd05"
RATES = (0, 15, 30, 45, 60, 75, 90)
BACE_PAIRS = {
    "ChiENN+E/Z": ("chienn-recipe-ez-do10-wd05", "ours-chienn-ez-early-off-epi-qt-do10-wd05"),
    "MolKGNN": ("molkg-recipe-do10-wd05", "ours-molkg-early-off-epi-qt-do10-wd05"),
    "D-MPNN": (CONTROL, SLA),
    "FP-RF": ("fp-rf", "fp-rf-em-gb"),
}
ODOR_PAIRS = {
    "ChiENN": (BACE_PAIRS["ChiENN+E/Z"][0] + "-e100", BACE_PAIRS["ChiENN+E/Z"][1] + "-e100-tau10"),
    "D-MPNN": (CONTROL, SLA),
    "MolKGNN": (BACE_PAIRS["MolKGNN"][0] + "-e100", BACE_PAIRS["MolKGNN"][1] + "-e100-tau10"),
}
ODOR_METRICS = (
    "pair_accuracy", "macro_auc", "macro_ap", "jaccard",
    "specified_jaccard", "achiral_jaccard", "specified_macro_auc", "achiral_macro_auc",
)


def experiment_groups():
    groups = {("bace", m) for pair in BACE_PAIRS.values() for m in pair}
    groups |= {("bace", "dmpnn"), ("bace", "chienn-recipe-do10-wd05")}
    groups |= {("bace", m + f"-cdrop{rate}") for m in (CONTROL, SLA) for rate in RATES[1:]}
    groups |= {("odor_val200", m) for pair in ODOR_PAIRS.values() for m in pair}
    return sorted(groups)


def section_for(domain):
    return "test_common" if domain == "odor_val200" else "test"


def paired_statistics(control, sla):
    """Use matching seed positions; t is the manuscript's descriptive paired t."""
    if len(control) != len(sla) or len(control) < 2:
        raise ValueError("Paired summaries need equal-length samples with at least two seeds")
    differences = [b - a for a, b in zip(control, sla)]
    delta = st.fmean(differences)
    sd = st.stdev(differences)
    se = sd / math.sqrt(len(differences))
    return dict(control_mean=st.fmean(control), control_sd=st.stdev(control),
                sla_mean=st.fmean(sla), sla_sd=st.stdev(sla), delta=delta,
                delta_sd=sd, se=se, t=delta / se if se else None,
                wins=sum(d > 0 for d in differences), n=len(differences),
                deltas=differences)


class PaperResults:
    """Load only the named paper cells, checking identities and common test scope."""

    def __init__(self, runs=None):
        self.runs = Path(runs or os.environ.get("SLA_RUNS_DIR", ROOT / "runs")).resolve()
        self.records = {}
        self.sources = []
        for domain, model in experiment_groups():
            for seed in SEEDS:
                path = self.runs / domain / model / f"seed{seed}" / "result.json"
                raw = path.read_bytes()
                blob = json.loads(raw)
                if (blob["domain"], blob["model"], blob["seed"]) != (domain, model, seed):
                    raise ValueError(f"Result identity does not match its path: {path}")
                expected_version = 5 if domain == "odor_val200" else 4
                if blob["split_version"] != expected_version:
                    raise ValueError(f"Unexpected split version: {path}")
                if domain == "odor_val200" and blob.get("test_common", {}).get("n") != 567:
                    raise ValueError(f"Odor paper analysis requires the common 567 test rows: {path}")
                self.records[domain, model, seed] = blob
                self.sources.append(dict(path=str(path.relative_to(self.runs)),
                                         sha256=hashlib.sha256(raw).hexdigest()))

    def values(self, domain, model, metric):
        section = section_for(domain)
        values = [self.records[domain, model, s][section][metric] for s in SEEDS]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f"Non-finite metric: {domain}/{model}/{metric}")
        return values

    def mean_sd(self, domain, model, metric):
        values = self.values(domain, model, metric)
        return st.fmean(values), st.stdev(values)

    def paired(self, domain, control, sla, metric):
        return paired_statistics(self.values(domain, control, metric),
                                 self.values(domain, sla, metric))

    def odor_snapshot(self):
        """Return the original Figure 5 input schema, freshly read from runs."""
        metrics = ("macro_auc", "macro_ap", "jaccard", "specified_jaccard",
                   "achiral_jaccard", "pair_accuracy", "pair_ci_low", "pair_ci_high",
                   "pair_tie_frac", "specified_macro_auc", "achiral_macro_auc")
        out = {}
        for backbone, models in ODOR_PAIRS.items():
            out[backbone] = {}
            for arm, model in zip(("base", "ours"), models):
                rows = {}
                for seed in SEEDS:
                    blob = self.records["odor_val200", model, seed]
                    rows[str(seed)] = {key: blob["test_common"][key] for key in metrics}
                    rows[str(seed)]["split_version"] = blob["split_version"]
                out[backbone][arm] = dict(cell=model, seeds=list(SEEDS), rows=rows)
        return out

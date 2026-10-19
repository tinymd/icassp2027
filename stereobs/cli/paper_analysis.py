"""Recompute manuscript tables, paired effects, and diagnostics from runs only."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st

from ..paper_results import (BACE_PAIRS, CONTROL, ODOR_METRICS, ODOR_PAIRS,
                             ROOT, RATES, SEEDS, SLA, PaperResults,
                             experiment_groups, paired_statistics, section_for)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row if k != "deltas"))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze(results):
    per_seed, aggregate, effects, cdrop, pooled, diagnostics = [], [], [], [], [], []
    for domain, model in experiment_groups():
        section = section_for(domain)
        first = results.records[domain, model, SEEDS[0]][section]
        for metric in sorted(first):
            values = [results.records[domain, model, s][section].get(metric) for s in SEEDS]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                continue
            identity = dict(domain=domain, model=model, section=section, metric=metric)
            aggregate.append(dict(**identity, mean=st.fmean(values), sd=st.stdev(values), n=5))
            per_seed.extend(dict(**identity, seed=s, value=v) for s, v in zip(SEEDS, values))

    for domain, pairs in (("bace", BACE_PAIRS), ("odor_val200", ODOR_PAIRS)):
        metrics = ODOR_METRICS if domain == "odor_val200" else (
            "macro_auc", "macro_ap", "specified_macro_auc", "achiral_macro_auc", "pair_accuracy")
        for backbone, (control, sla) in pairs.items():
            for metric in metrics:
                effects.append(dict(domain=domain, backbone=backbone, section=section_for(domain),
                                    control=control, sla=sla, metric=metric,
                                    **results.paired(domain, control, sla, metric)))
    for rate in RATES:
        suffix = f"-cdrop{rate}" if rate else ""
        for metric in ("macro_auc", "pair_accuracy"):
            cdrop.append(dict(rate=rate, metric=metric,
                              **results.paired("bace", CONTROL + suffix, SLA + suffix, metric)))
    for metric in ODOR_METRICS:
        control = [v for a, _ in ODOR_PAIRS.values() for v in results.values("odor_val200", a, metric)]
        sla = [v for _, b in ODOR_PAIRS.values() for v in results.values("odor_val200", b, metric)]
        pooled.append(dict(metric=metric, **paired_statistics(control, sla)))
    for name, control, sla in (("stereo_vs_blind", "dmpnn", CONTROL),
                               ("ez_vs_chienn", "chienn-recipe-do10-wd05", BACE_PAIRS["ChiENN+E/Z"][0])):
        for metric in ("macro_auc", "pair_accuracy"):
            diagnostics.append(dict(comparison=name, metric=metric, control=control, sla=sla,
                                    **results.paired("bace", control, sla, metric)))
    return dict(aggregate=aggregate, per_seed=per_seed, paired_effects=effects,
                cdrop=cdrop, odor_pooled=pooled, diagnostics=diagnostics)


def report(stats, results):
    lines = ["# Paper analysis from runs", "",
             "28 experiment groups × 5 matched training seeds. Means and sample standard deviations; "
             "BACE uses `test`, odor uses `test_common` (567 molecules).", "",
             "## BACE", "",
             "| Backbone | Control AUC | SLA AUC | Paired Δ | Positive seeds |",
             "|---|---:|---:|---:|---:|"]
    for r in stats["paired_effects"]:
        if r["domain"] == "bace" and r["metric"] == "macro_auc":
            lines.append(f"| {r['backbone']} | {r['control_mean']:.4f} ± {r['control_sd']:.4f} "
                         f"| {r['sla_mean']:.4f} ± {r['sla_sd']:.4f} | {r['delta']:+.4f} | {r['wins']}/5 |")
    lines += ["", "## BACE stereoisomer diagnostic", "",
              "| Model | Pair accuracy | Ties | Mean absolute prediction gap |",
              "|---|---:|---:|---:|"]
    for label, model in (("Blind D-MPNN", "dmpnn"), ("Stereo control", CONTROL), ("SLA", SLA)):
        pair, sd = results.mean_sd("bace", model, "pair_accuracy")
        ties = st.fmean(results.values("bace", model, "pair_tie_frac"))
        gap = st.fmean(results.values("bace", model, "pair_mean_abs_gap"))
        lines.append(f"| {label} | {pair:.3f} ± {sd:.3f} | {ties:.2f} | {gap:.6f} |")
    lines += ["", "## BACE configuration drop", "",
              "| Drop (%) | Control AUC | SLA AUC | AUC Δ | Control pair | SLA pair |",
              "|---|---:|---:|---:|---:|---:|"]
    for rate in RATES:
        auc = next(r for r in stats["cdrop"] if r["rate"] == rate and r["metric"] == "macro_auc")
        pair = next(r for r in stats["cdrop"] if r["rate"] == rate and r["metric"] == "pair_accuracy")
        lines.append(f"| {rate} | {auc['control_mean']:.4f} | {auc['sla_mean']:.4f} | "
                     f"{auc['delta']:+.4f} | {pair['control_mean']:.3f} | {pair['sla_mean']:.3f} |")
    lines += ["", "## Odor: paired effects by backbone", "",
              "| Backbone | Metric | Control | SLA | Paired Δ | Positive seeds |",
              "|---|---|---:|---:|---:|---:|"]
    for r in stats["paired_effects"]:
        if r["domain"] == "odor_val200":
            lines.append(f"| {r['backbone']} | {r['metric']} | {r['control_mean']:.6f} | "
                         f"{r['sla_mean']:.6f} | {r['delta']:+.6f} | {r['wins']}/5 |")
    lines += ["", "## Odor: manuscript pooled summary", "",
              "| Metric | Paired Δ | t | Positive comparisons |",
              "|---|---:|---:|---:|"]
    for r in stats["odor_pooled"]:
        t = f"{r['t']:.2f}" if r['t'] is not None else "undefined"
        lines.append(f"| {r['metric']} | {r['delta']:+.6f} | {t} | {r['wins']}/{r['n']} |")
    lines += ["", "The pooled summary follows the manuscript's three-backbone × five-seed convention. "
              "These comparisons share a dataset; they are not 15 independent dataset experiments.", "",
              "`aggregate.csv` contains every numeric evaluation field. `diagnostics.csv` includes "
              "stereo-versus-blind and E/Z-versus-ChiENN paired comparisons. "
              "`sources.json` records the SHA-256 of each input result.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Input directory (default: repository runs/)")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/tables/paper")
    args = parser.parse_args()
    results = PaperResults(args.runs)
    stats = analyze(results)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in stats.items():
        write_csv(args.out / f"{name}.csv", rows)
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    (args.out / "summary.md").write_text(report(stats, results))
    (args.out / "odorval200_results.json").write_text(json.dumps(results.odor_snapshot(), indent=2) + "\n")
    input_root = (str(results.runs.relative_to(ROOT)) if results.runs.is_relative_to(ROOT)
                  else str(results.runs))
    (args.out / "sources.json").write_text(json.dumps(dict(runs=input_root, inputs=results.sources), indent=2) + "\n")
    print(f"Analyzed {len(results.records)} seed results in {len(experiment_groups())} groups.")
    print(f"Paper statistics: {args.out.resolve() / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

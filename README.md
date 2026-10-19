# SLA: Stereoisomer Latent Attribution

Code, datasets, and experiment records for the ICASSP 2027 paper on learning
with partially observed molecular stereochemistry. SLA treats unrecorded
configurations as latent variables and learns candidate attribution from
observed property labels.

## Environment

The training environment uses Python 3.10, PyTorch 2.4.0, and CUDA 12.4.

```bash
conda create -n molstereo python=3.10
conda activate molstereo
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.4.0+cu124
pip install -r requirements.txt
```

Run the following commands from the repository root. Activate `molstereo` when
returning to an existing installation.

## Datasets and experiments

| Dataset | Molecules | Tasks | Train / validation / test |
|---|---:|---:|---|
| BACE-1 (`bace`) | 1,513 | 1 | 1,370 / 61 / 82 |
| GoodScents–Leffingwell (`odor_val200`) | 5,463 | 32 | 4,469 / 426 / 568 |

Splits group molecules by connectivity, keeping stereoisomers in the same
partition. The split seed is fixed at `20270912`; the five training seeds are
`20270912`–`20270916`. Odor model comparisons use the common set of 567 test
molecules recorded in `test_common`.

Experiments include D-MPNN, ChiENN+E/Z, and MolKGNN control/SLA pairs on both
datasets; FP-RF and its SLA counterpart on BACE; the BACE blind D-MPNN and
ChiENN comparisons; and BACE configuration-drop rates of 15%, 30%, 45%, 60%,
75%, and 90%. There are 28 experiment groups and 140 seed results.

## Analyze the supplied paper results

[`runs/`](runs) contains the original experiment records accompanying the
paper. Recompute the numerical summaries without training:

```bash
python -m stereobs.cli.paper_analysis
```

Generate the numerical summaries and result figures (Figures 3, 4, and 5):

```bash
bash analyze_paper.sh
```

The result figures require Matplotlib, which is included in the training
environment. For analysis without the training environment, install
`requirements-figures.txt`. Every result figure reads `runs/` directly.

The analysis reads the per-seed `result.json` files directly. It computes means,
sample standard deviations, paired SLA–control differences, positive-seed
counts, the configuration-drop sweep, stereo-input comparisons, and the odor
pooled statistics using the manuscript's aggregation convention.

| Output | Contents |
|---|---|
| `runs/tables/paper/summary.md` | Readable summary of the paper analyses |
| `runs/tables/paper/aggregate.csv` | Per-model means and standard deviations |
| `runs/tables/paper/per_seed.csv` | Individual seed metrics |
| `runs/tables/paper/paired_effects.csv` | Control/SLA paired comparisons |
| `runs/tables/paper/cdrop.csv` | BACE configuration-drop results |
| `runs/tables/paper/diagnostics.csv` | Stereo-input and E/Z comparisons |
| `runs/tables/paper/odor_pooled.csv` | Odor pooled differences and t statistics |
| `runs/tables/paper/summary.json` | Complete machine-readable analysis |
| `runs/tables/paper/sources.json` | Input result paths and SHA-256 hashes |

PDFs and PNGs are written to `figures/figure03/bace.*` (BACE),
`figures/figure04/cdrop.*` (configuration drop), and
`figures/figure05/odor.*` (odor). Plotting scripts and their shared palette are
included under [`figures/`](figures).

## Run the experiments

Launch the full experiment suite on GPUs **0 and 1**:

```bash
nohup ./run_paper_dual_gpu.sh > /tmp/icassp2027_dual_gpu_master.log 2>&1 &
```

Training uses the recipes in [`stereobs/config.py`](stereobs/config.py) and
writes to `runs/<dataset>/<model>/seed<seed>/`. Existing cells are reused when
their saved configuration and provenance match the requested run; other cells
are trained again. Run the analysis commands above after training to summarize
the resulting experiments.

The master log lists the two GPU worker logs in
`/tmp/icassp2027_dual_gpu_logs/`. Preview the experiment commands without training:

```bash
DRY_RUN=1 ./run_paper_dual_gpu.sh
```

To run one model and one seed:

```bash
python -m stereobs.cli.run_all \
  --domain bace --only ours-dmpnn-bramp-early-off-epi-qt-do10-wd05 \
  --seeds 20270912 --device cuda:0 --workers 3
```

Each completed neural run includes `result.json`, `report.txt`, `train.log`, and
`model.pt`. Forest runs include the result, report, and log. Saved JSON records
include training parameters, split information, seed, evaluation metrics, and
training history.

## Repository layout

| Path | Purpose |
|---|---|
| `stereobs/config.py` | Datasets, models, and training recipes |
| `stereobs/dataset/` | Data indices, candidate configurations, splits, and features |
| `stereobs/encoders/` | Backbone implementations and adapters |
| `stereobs/model/` | SLA observation model and candidate attribution |
| `stereobs/src/` | Training, inference, and result serialization |
| `stereobs/cli/` | Experiment, cache, and analysis commands |
| `data/`, `cache/` | Dataset assets and reusable features |
| `runs/` | Experiment records and generated analysis tables |
| `figures/` | Public scripts and assets for result Figures 3, 4, and 5 |
| `repos/chienn/` | ChiENN source dependency and upstream license files |

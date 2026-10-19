#!/usr/bin/env bash
# Recompute paper statistics and public result figures; no training.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIGURE_PYTHON_BIN="${FIGURE_PYTHON_BIN:-$PYTHON_BIN}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icassp2027_matplotlib}"
mkdir -p "$MPLCONFIGDIR"

"$PYTHON_BIN" -m stereobs.cli.paper_analysis
for script in \
  figure03/make_bace.py \
  figure04/make_cdrop.py \
  figure05/make_odor.py; do
  "$FIGURE_PYTHON_BIN" "figures/$script"
done
echo "Paper statistics: runs/tables/paper/summary.md"
echo "Result figures: figures/figure03 through figure05"

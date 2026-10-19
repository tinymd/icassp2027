#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS="${WORKERS:-3}"
SEEDS="${SEEDS:-20270912,20270913,20270914,20270915,20270916}"
LOG_DIR="${LOG_DIR:-/tmp/icassp2027_dual_gpu_logs}"
mkdir -p "$LOG_DIR"
RUN_ID="$(date '+%Y%m%d-%H%M%S')"
GPU0_LOG="$LOG_DIR/gpu0-$RUN_ID.log"
GPU1_LOG="$LOG_DIR/gpu1-$RUN_ID.log"
run_args=()
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  run_args=(--dry-run)
fi

run_group() {
  local gpu="$1" domain="$2" models="$3"
  local model model_workers
  local -a model_list
  IFS=, read -r -a model_list <<< "$models"
  for model in "${model_list[@]}"; do
    # run_all validates saved configuration and split metadata before skipping.
    # A report's existence alone does not make an old recipe current.
    model_workers="$WORKERS"
    case "$model" in
      ours-molkg-early-off-epi-qt-do10-wd05|ours-molkg-early-off-epi-qt-do10-wd05-e100-tau10)
        model_workers=1 ;;
    esac
    echo "[$(date '+%F %T')] GPU $gpu | $domain/$model | seeds $SEEDS | workers $model_workers"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u -m stereobs.cli.run_all \
      --only "$model" --domain "$domain" --device cuda:0 \
      --workers "$model_workers" --seeds "$SEEDS" "${run_args[@]}"
  done
}

run_cdrop_group() {
  local gpu="$1" first_rate="$2" second_rate="$3" third_rate="$4"
  local control="dmpnn-stereo-recipe-do10-wd05"
  local sla="ours-dmpnn-bramp-early-off-epi-qt-do10-wd05"
  local rate
  for rate in "$first_rate" "$second_rate" "$third_rate"; do
    run_group "$gpu" bace "${control}-cdrop${rate},${sla}-cdrop${rate}"
  done
}

gpu0() {
  run_group 0 bace \
    "chienn-recipe-ez-do10-wd05,ours-chienn-ez-early-off-epi-qt-do10-wd05,molkg-recipe-do10-wd05,ours-molkg-early-off-epi-qt-do10-wd05,fp-rf,fp-rf-em-gb,chienn-recipe-do10-wd05"
  run_group 0 odor_val200 \
    "dmpnn-stereo-recipe-do10-wd05,ours-dmpnn-bramp-early-off-epi-qt-do10-wd05,chienn-recipe-ez-do10-wd05-e100,ours-chienn-ez-early-off-epi-qt-do10-wd05-e100-tau10"
  run_cdrop_group 0 15 45 75
}

gpu1() {
  run_group 1 bace \
    "dmpnn-stereo-recipe-do10-wd05,ours-dmpnn-bramp-early-off-epi-qt-do10-wd05,dmpnn"
  run_group 1 odor_val200 \
    "molkg-recipe-do10-wd05-e100,ours-molkg-early-off-epi-qt-do10-wd05-e100-tau10"
  run_cdrop_group 1 30 60 90
}

echo "Logs: $GPU0_LOG and $GPU1_LOG"
gpu0 >"$GPU0_LOG" 2>&1 &
pid0=$!
gpu1 >"$GPU1_LOG" 2>&1 &
pid1=$!

status=0
wait "$pid0" || status=1
wait "$pid1" || status=1

if (( status != 0 )); then
  echo "At least one GPU task failed; inspect $GPU0_LOG and $GPU1_LOG" >&2
  exit 1
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "Dry run completed; no training started."
else
  echo "All requested model/domain/seed runs completed."
fi

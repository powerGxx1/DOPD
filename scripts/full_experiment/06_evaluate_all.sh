#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"
print_shard_context

shopt -s nullglob
run_paths=("${RUN_DIR}"/*)
shopt -u nullglob
if (( ${#run_paths[@]} == 0 )); then
  echo "No training runs found in ${RUN_DIR}. Train models before evaluation." >&2
  exit 1
fi

run_index=0
for run_path in "${run_paths[@]}"; do
  [ -d "${run_path}" ] || continue
  checkpoint="${run_path}/final"
  if [ ! -d "${checkpoint}" ]; then
    echo "Missing final checkpoint: ${checkpoint}" >&2
    exit 1
  fi

  current_index="${run_index}"
  run_index=$((run_index + 1))
  if ! should_run_shard "${current_index}"; then
    continue
  fi

  eval_dir="${run_path}/eval"
  if [ -e "${eval_dir}" ]; then
    echo "Refusing to overwrite existing evaluation directory: ${eval_dir}" >&2
    echo "Choose a new RUN_TAG and run the pipeline from scratch." >&2
    exit 1
  fi

  python -m dopd.evaluate_checkpoint \
    --checkpoint "${checkpoint}" \
    --datasets "${EVAL_DATASETS[@]}" \
    --output-dir "${eval_dir}" \
    --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-256}" \
    --batch-size "${EVAL_BATCH_SIZE:-1}" \
    --max-samples "${EVAL_MAX_SAMPLES:--1}"
done

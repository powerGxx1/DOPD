#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

python -m dopd.aggregate_results \
  --runs-dir "${RUN_DIR}" \
  --output-dir "${TABLE_DIR}" \
  --tables dataset_statistics main_results data_scale weight_ablation threshold_ablation topk_ablation reward_ablation model_size_ablation

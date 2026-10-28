#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export RUN_TAG="${RUN_TAG:-dopd_$(date +%Y%m%d_%H%M%S)}"
target="${EXPERIMENT_ROOT:-${REPO_ROOT}/outputs/experiments/${RUN_TAG}}"

if [ -e "${target}" ]; then
  echo "Refusing to reuse existing experiment directory: ${target}" >&2
  exit 1
fi

"${SCRIPT_DIR}/00_validate_environment.sh"
"${SCRIPT_DIR}/01_download_models.sh"
"${SCRIPT_DIR}/02_cache_datasets.sh"
"${SCRIPT_DIR}/03_generate_manifests.sh"
"${SCRIPT_DIR}/10_run_main_4gpu.sh"
"${SCRIPT_DIR}/11_run_ablations_4gpu.sh"
"${SCRIPT_DIR}/12_evaluate_4gpu.sh"
"${SCRIPT_DIR}/07_aggregate_tables.sh"
"${SCRIPT_DIR}/08_make_figures.sh"

echo "Completed from-scratch four-GPU experiment: ${target}"

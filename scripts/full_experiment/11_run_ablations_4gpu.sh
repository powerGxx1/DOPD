#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"
launch_gpu_shards "${SCRIPT_DIR}/05_run_ablations.sh" "ablation"

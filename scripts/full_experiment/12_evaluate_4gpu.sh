#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"
launch_gpu_shards "${SCRIPT_DIR}/06_evaluate_all.sh" "evaluation"

#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"
launch_gpu_shards "${SCRIPT_DIR}/04_run_main_results.sh" "main"

#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

python -m dopd.make_figures \
  --runs-dir "${RUN_DIR}" \
  --tables-dir "${TABLE_DIR}" \
  --output-dir "${FIGURE_DIR}" \
  --figures training_curve average_js token_heatmap js_histogram

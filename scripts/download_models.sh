#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-dopd}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
MAIN_TEACHER="${MAIN_TEACHER:-Qwen/Qwen2.5-Math-1.5B-Instruct}"
SMALL_TEACHER="${SMALL_TEACHER:-Qwen/Qwen2.5-0.5B-Instruct}"
MAIN_STUDENT="${MAIN_STUDENT:-Qwen/Qwen2.5-0.5B}"
LARGE_STUDENT="${LARGE_STUDENT:-Qwen/Qwen2.5-Math-1.5B}"

export HF_ENDPOINT
if command -v conda >/dev/null 2>&1; then
  CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"
else
  CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniconda3}"
fi
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Cannot find Conda under ${CONDA_ROOT}; set CONDA_ROOT explicitly." >&2
  exit 1
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

hf download "${MAIN_TEACHER}" --max-workers 8
hf download "${MAIN_STUDENT}" --max-workers 8
hf download "${SMALL_TEACHER}" --max-workers 8
hf download "${LARGE_STUDENT}" --max-workers 8

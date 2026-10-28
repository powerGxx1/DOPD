#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-dopd}"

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

cd "${REPO_ROOT}"

python -m compileall -q dopd scripts tests
python -m pytest -q

while IFS= read -r -d '' script; do
  bash -n "${script}"
done < <(find scripts -type f -name '*.sh' -print0)

python - <<'PY'
from pathlib import Path

from dopd.config import load_config

for path in sorted(Path("configs").glob("*.yaml")):
    config = load_config(path)
    assert config.train.max_steps > 0, path
    assert config.train.batch_size > 0, path
print("Static configs: OK")
PY

tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT
(
  export RUN_TAG=repository_test
  export EXPERIMENT_ROOT="${tmp_dir}/experiment"
  source scripts/full_experiment/common.sh
  generated="${CONFIG_DIR}/generated_test.yaml"
  write_train_config \
    "${generated}" "grpo_dopd" "dopd" \
    "${MAIN_TEACHER}" "${MAIN_STUDENT}" 1 42 \
    "${RUN_DIR}/generated_test" "js" 0.1 1.0 positive
  python - "${generated}" <<'PY'
import sys

from dopd.config import load_config

config = load_config(sys.argv[1])
assert config.train.mode == "grpo_dopd"
assert config.train.max_steps == 1
assert config.distill.weight_method == "js"
assert config.distill.js_threshold == 0.1
assert config.data.train_datasets == ("gsm8k", "math")
print("Generated formal config: OK")
PY
)

echo "Repository checks passed."

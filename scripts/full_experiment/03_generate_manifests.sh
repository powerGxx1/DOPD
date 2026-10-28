#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

for size in "${TRAIN_SIZES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    python -m dopd.generate_manifests \
      --train-datasets gsm8k math \
      --train-size "${size}" \
      --seed "${seed}" \
      --output "${MANIFEST_DIR}/train_n${size}_seed${seed}.jsonl"
  done
done

python -m dopd.generate_manifests \
  --eval-datasets "${EVAL_DATASETS[@]}" \
  --output "${MANIFEST_DIR}/eval_all.jsonl"

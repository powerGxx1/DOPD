#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"
print_shard_context

METHODS=(sft dopd grpo vanilla_opd entropy_opd dopd_threshold)
run_index=0

for size in "${TRAIN_SIZES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for method in "${METHODS[@]}"; do
      current_index="${run_index}"
      run_index=$((run_index + 1))
      if ! should_run_shard "${current_index}"; then
        continue
      fi

      run_id="${method}_$(slugify "${MAIN_TEACHER}")_$(slugify "${MAIN_STUDENT}")_n${size}_seed${seed}"
      out_dir="${RUN_DIR}/${run_id}"
      cfg="${CONFIG_DIR}/${run_id}.yaml"
      echo "[main][shard ${SHARD_ID}/${NUM_SHARDS}][run ${current_index}] ${run_id}"
      require_new_run_dir "${out_dir}"

      case "${method}" in
        sft)
          write_train_config "${cfg}" "sft" "vanilla_opd" "${MAIN_TEACHER}" "${MAIN_STUDENT}" "${size}" "${seed}" "${out_dir}" "all_token" "0.0" "1.0" "none"
          python -m dopd.train --config "${cfg}"
          ;;
        grpo)
          write_train_config "${cfg}" "grpo" "vanilla_opd" "${MAIN_TEACHER}" "${MAIN_STUDENT}" "${size}" "${seed}" "${out_dir}" "all_token" "0.0" "1.0" "none"
          python -m dopd.train_grpo --config "${cfg}"
          ;;
        vanilla_opd)
          write_train_config "${cfg}" "grpo_opd" "vanilla_opd" "${MAIN_TEACHER}" "${MAIN_STUDENT}" "${size}" "${seed}" "${out_dir}" "all_token" "0.0" "1.0" "none"
          python -m dopd.train_dopd_grpo --config "${cfg}"
          ;;
        entropy_opd)
          write_train_config "${cfg}" "grpo_opd" "entropy_opd" "${MAIN_TEACHER}" "${MAIN_STUDENT}" "${size}" "${seed}" "${out_dir}" "entropy" "0.0" "1.0" "none"
          python -m dopd.train_dopd_grpo --config "${cfg}"
          ;;
        dopd)
          write_train_config "${cfg}" "grpo_dopd" "dopd" "${MAIN_TEACHER}" "${MAIN_STUDENT}" "${size}" "${seed}" "${out_dir}" "js" "0.0" "1.0" "positive"
          python -m dopd.train_dopd_grpo --config "${cfg}"
          ;;
        dopd_threshold)
          write_train_config "${cfg}" "grpo_dopd" "dopd" "${MAIN_TEACHER}" "${MAIN_STUDENT}" "${size}" "${seed}" "${out_dir}" "js" "0.1" "1.0" "positive"
          python -m dopd.train_dopd_grpo --config "${cfg}"
          ;;
      esac
    done
  done
done

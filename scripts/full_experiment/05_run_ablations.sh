#!/usr/bin/env bash
set -euo pipefail

export ABLATION_BASE_SIZE="${ABLATION_BASE_SIZE:-1000}"

source "$(dirname "$0")/common.sh"
print_shard_context

if ! [[ "${ABLATION_BASE_SIZE}" =~ ^[0-9]+$ ]] || (( ABLATION_BASE_SIZE < 1 )); then
  echo "ABLATION_BASE_SIZE must be a positive integer, got: ${ABLATION_BASE_SIZE}" >&2
  exit 1
fi

BASE_SIZE="${ABLATION_BASE_SIZE}"
RUN_INDEX=0

run_dopd_variant() {
  local variant="$1"
  local method="$2"
  local weight_method="$3"
  local threshold="$4"
  local topk="$5"
  local reward="$6"
  local teacher="$7"
  local student="$8"

  for seed in "${SEEDS[@]}"; do
    local current_index="${RUN_INDEX}"
    RUN_INDEX=$((RUN_INDEX + 1))
    if ! should_run_shard "${current_index}"; then
      continue
    fi

    run_id="ablation_${variant}_$(slugify "${teacher}")_$(slugify "${student}")_n${BASE_SIZE}_seed${seed}"
    out_dir="${RUN_DIR}/${run_id}"
    cfg="${CONFIG_DIR}/${run_id}.yaml"
    echo "[ablation][shard ${SHARD_ID}/${NUM_SHARDS}][run ${current_index}] ${run_id}"
    require_new_run_dir "${out_dir}"
    write_train_config "${cfg}" "grpo_dopd" "${method}" "${teacher}" "${student}" "${BASE_SIZE}" "${seed}" "${out_dir}" "${weight_method}" "${threshold}" "${topk}" "${reward}"
    python -m dopd.train_dopd_grpo --config "${cfg}"
  done
}

for weight in all_token js cosine l2; do
  case "${weight}" in
    all_token) run_dopd_variant "weight_all_token" "vanilla_opd" "all_token" "0.0" "1.0" "none" "${MAIN_TEACHER}" "${MAIN_STUDENT}" ;;
    js) run_dopd_variant "weight_js" "dopd" "js" "0.0" "1.0" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}" ;;
    cosine) run_dopd_variant "weight_cosine" "dopd" "cosine" "0.0" "1.0" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}" ;;
    l2) run_dopd_variant "weight_l2" "dopd" "l2" "0.0" "1.0" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}" ;;
  esac
done

for tau in 0 0.05 0.1 0.2; do
  run_dopd_variant "threshold_${tau}" "dopd" "js" "${tau}" "1.0" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}"
done

for topk in 0.1 0.2 0.4 1.0; do
  run_dopd_variant "topk_${topk}" "dopd" "js" "0.0" "${topk}" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}"
done

for reward in none positive full; do
  run_dopd_variant "reward_${reward}" "dopd" "js" "0.0" "1.0" "${reward}" "${MAIN_TEACHER}" "${MAIN_STUDENT}"
done

run_dopd_variant "teacher_small" "dopd" "js" "0.0" "1.0" "positive" "${SMALL_TEACHER}" "${MAIN_STUDENT}"
run_dopd_variant "teacher_main" "dopd" "js" "0.0" "1.0" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}"
run_dopd_variant "student_small" "dopd" "js" "0.0" "1.0" "positive" "${MAIN_TEACHER}" "${MAIN_STUDENT}"
run_dopd_variant "student_large" "dopd" "js" "0.0" "1.0" "positive" "${MAIN_TEACHER}" "${LARGE_STUDENT}"

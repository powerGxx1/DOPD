#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
CONDA_ENV="${CONDA_ENV:-dopd}"
RUN_TAG="${RUN_TAG:-}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
SPEED_PROFILE="${SPEED_PROFILE:-balanced}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
STOP_ON_BOXED_ANSWER="${STOP_ON_BOXED_ANSWER:-true}"
STOP_MIN_NEW_TOKENS="${STOP_MIN_NEW_TOKENS:-8}"
LOG_EVERY="${LOG_EVERY:-5}"
SAVE_EVERY="${SAVE_EVERY:-500}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_ID="${SHARD_ID:-0}"

if [ -z "${RUN_TAG}" ]; then
  echo "RUN_TAG is required. Use a new value for every from-scratch experiment." >&2
  echo "Example: export RUN_TAG=dopd_$(date +%Y%m%d_%H%M%S)" >&2
  exit 1
fi
if ! [[ "${RUN_TAG}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_TAG may contain only letters, digits, dot, underscore, and hyphen." >&2
  exit 1
fi

export HF_ENDPOINT
export PYTORCH_CUDA_ALLOC_CONF
export CUDA_MODULE_LOADING

if command -v conda >/dev/null 2>&1; then
  CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"
else
  CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniconda3}"
fi
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Cannot find conda initialization under ${CONDA_ROOT}. Set CONDA_ROOT explicitly." >&2
  exit 1
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if ! [[ "${NUM_SHARDS}" =~ ^[0-9]+$ ]] || (( NUM_SHARDS < 1 )); then
  echo "NUM_SHARDS must be a positive integer, got: ${NUM_SHARDS}" >&2
  exit 1
fi

if ! [[ "${SHARD_ID}" =~ ^[0-9]+$ ]] || (( SHARD_ID < 0 || SHARD_ID >= NUM_SHARDS )); then
  echo "SHARD_ID must be an integer in [0, NUM_SHARDS), got SHARD_ID=${SHARD_ID}, NUM_SHARDS=${NUM_SHARDS}" >&2
  exit 1
fi

case "${SPEED_PROFILE}" in
  safe)
    GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
    ROLLOUT_CHUNK_SIZE="${ROLLOUT_CHUNK_SIZE:-1}"
    LOGIT_CHUNK_SIZE="${LOGIT_CHUNK_SIZE:-1}"
    EMPTY_CACHE_EVERY="${EMPTY_CACHE_EVERY:-1}"
    EMPTY_CACHE_BETWEEN_CHUNKS="${EMPTY_CACHE_BETWEEN_CHUNKS:-true}"
    ;;
  balanced)
    GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
    ROLLOUT_CHUNK_SIZE="${ROLLOUT_CHUNK_SIZE:-2}"
    LOGIT_CHUNK_SIZE="${LOGIT_CHUNK_SIZE:-2}"
    EMPTY_CACHE_EVERY="${EMPTY_CACHE_EVERY:-10}"
    EMPTY_CACHE_BETWEEN_CHUNKS="${EMPTY_CACHE_BETWEEN_CHUNKS:-false}"
    ;;
  fast)
    GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-false}"
    ROLLOUT_CHUNK_SIZE="${ROLLOUT_CHUNK_SIZE:-4}"
    LOGIT_CHUNK_SIZE="${LOGIT_CHUNK_SIZE:-4}"
    EMPTY_CACHE_EVERY="${EMPTY_CACHE_EVERY:-0}"
    EMPTY_CACHE_BETWEEN_CHUNKS="${EMPTY_CACHE_BETWEEN_CHUNKS:-false}"
    ;;
  *)
    echo "SPEED_PROFILE must be one of: safe, balanced, fast; got: ${SPEED_PROFILE}" >&2
    exit 1
    ;;
esac

read -r -a SEEDS <<< "${SEEDS_LIST:-42 43 44}"
read -r -a TRAIN_SIZES <<< "${TRAIN_SIZES_LIST:-1000 2500}"
read -r -a EVAL_DATASETS <<< "${EVAL_DATASETS_LIST:-gsm8k math500 svamp asdiv}"

MAIN_TEACHER="${MAIN_TEACHER:-Qwen/Qwen2.5-Math-1.5B-Instruct}"
SMALL_TEACHER="${SMALL_TEACHER:-Qwen/Qwen2.5-0.5B-Instruct}"
MAIN_STUDENT="${MAIN_STUDENT:-Qwen/Qwen2.5-0.5B}"
LARGE_STUDENT="${LARGE_STUDENT:-Qwen/Qwen2.5-Math-1.5B}"

EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${REPO_ROOT}/outputs/experiments/${RUN_TAG}}"
CONFIG_DIR="${EXPERIMENT_ROOT}/generated_configs"
RUN_DIR="${EXPERIMENT_ROOT}/runs"
MANIFEST_DIR="${EXPERIMENT_ROOT}/dataset_manifests"
TABLE_DIR="${EXPERIMENT_ROOT}/tables"
FIGURE_DIR="${EXPERIMENT_ROOT}/figures"
LOG_DIR="${EXPERIMENT_ROOT}/logs"

export REPO_ROOT RUN_TAG EXPERIMENT_ROOT CONFIG_DIR RUN_DIR MANIFEST_DIR TABLE_DIR FIGURE_DIR LOG_DIR

mkdir -p "${CONFIG_DIR}" "${RUN_DIR}" "${MANIFEST_DIR}" "${TABLE_DIR}" "${FIGURE_DIR}" "${LOG_DIR}"

slugify() {
  printf '%s' "$1" | tr '/:.' '___' | tr -cd 'A-Za-z0-9_+-'
}

timestamp() {
  date +"%Y%m%d_%H%M%S"
}

should_run_shard() {
  local run_index="$1"
  (( run_index % NUM_SHARDS == SHARD_ID ))
}

print_shard_context() {
  echo "REPO_ROOT=${REPO_ROOT}"
  echo "RUN_TAG=${RUN_TAG}"
  echo "EXPERIMENT_ROOT=${EXPERIMENT_ROOT}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "NUM_SHARDS=${NUM_SHARDS}"
  echo "SHARD_ID=${SHARD_ID}"
  echo "SPEED_PROFILE=${SPEED_PROFILE}"
  echo "ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION}"
  echo "ROLLOUT_CHUNK_SIZE=${ROLLOUT_CHUNK_SIZE}"
  echo "LOGIT_CHUNK_SIZE=${LOGIT_CHUNK_SIZE}"
  echo "GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING}"
  echo "NUM_GENERATIONS=${NUM_GENERATIONS}"
  echo "MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH}"
  echo "MAX_NEW_TOKENS=${MAX_NEW_TOKENS}"
  echo "STOP_ON_BOXED_ANSWER=${STOP_ON_BOXED_ANSWER}"
}

require_new_run_dir() {
  local path="$1"
  if [ -e "${path}" ]; then
    echo "Refusing to reuse an existing run directory: ${path}" >&2
    echo "Choose a new RUN_TAG to start from scratch." >&2
    exit 1
  fi
}

launch_gpu_shards() {
  local worker_script="$1"
  local label="$2"
  local gpu_ids_raw="${GPU_IDS_LIST:-0 1 2 3}"
  local -a gpu_ids pids logs
  local shard_id gpu_id log_file pid
  local failed=0

  read -r -a gpu_ids <<< "${gpu_ids_raw//,/ }"
  if (( ${#gpu_ids[@]} == 0 )); then
    echo "GPU_IDS_LIST must contain at least one GPU id." >&2
    return 1
  fi

  for shard_id in "${!gpu_ids[@]}"; do
    gpu_id="${gpu_ids[${shard_id}]}"
    log_file="${LOG_DIR}/${label}_gpu${gpu_id}_shard${shard_id}.log"
    if [ -e "${log_file}" ]; then
      echo "Refusing to overwrite existing log: ${log_file}" >&2
      return 1
    fi
    echo "Launching ${label} shard ${shard_id}/${#gpu_ids[@]} on GPU ${gpu_id}; log=${log_file}"
    (
      CUDA_VISIBLE_DEVICES="${gpu_id}" \
      NUM_SHARDS="${#gpu_ids[@]}" \
      SHARD_ID="${shard_id}" \
      bash "${worker_script}"
    ) >"${log_file}" 2>&1 &
    pid=$!
    pids+=("${pid}")
    logs+=("${log_file}")
  done

  for shard_id in "${!pids[@]}"; do
    if ! wait "${pids[${shard_id}]}"; then
      echo "${label} shard ${shard_id} failed; inspect ${logs[${shard_id}]}" >&2
      failed=1
    fi
  done
  return "${failed}"
}

write_train_config() {
  local path="$1"
  local mode="$2"
  local method="$3"
  local teacher="$4"
  local student="$5"
  local train_size="$6"
  local seed="$7"
  local output_dir="$8"
  local weight_method="${9:-}"
  local js_threshold="${10:-0.0}"
  local topk_ratio="${11:-1.0}"
  local reward_mode="${12:-positive}"

  cat > "${path}" <<YAML
model:
  teacher_name: ${teacher}
  student_name: ${student}
  torch_dtype: bfloat16
  attn_implementation: ${ATTN_IMPLEMENTATION}
  gradient_checkpointing: ${GRADIENT_CHECKPOINTING}
  use_lora: true
  lora_r: 16
  lora_alpha: 32
  lora_dropout: 0.05

data:
  train_datasets: [gsm8k, math]
  eval_datasets: [gsm8k, math500, svamp, asdiv]
  max_train_samples: ${train_size}
  max_eval_samples: -1
  seed: ${seed}

distill:
  method: ${method}
  weight_method: ${weight_method:-${method}}
  temperature: 1.0
  js_threshold: ${js_threshold}
  topk_ratio: ${topk_ratio}
  reward_mode: ${reward_mode}
  normalize_by: weight

train:
  output_dir: ${output_dir}
  mode: ${mode}
  batch_size: 1
  num_generations: ${NUM_GENERATIONS}
  rollout_chunk_size: ${ROLLOUT_CHUNK_SIZE}
  logit_chunk_size: ${LOGIT_CHUNK_SIZE}
  max_prompt_length: ${MAX_PROMPT_LENGTH}
  max_new_tokens: ${MAX_NEW_TOKENS}
  max_steps: ${train_size}
  learning_rate: 1.0e-5
  weight_decay: 0.0
  gradient_accumulation_steps: 1
  log_every: ${LOG_EVERY}
  save_every: ${SAVE_EVERY}
  empty_cache_every: ${EMPTY_CACHE_EVERY}
  empty_cache_between_chunks: ${EMPTY_CACHE_BETWEEN_CHUNKS}
  generation_temperature: 0.7
  generation_top_p: 0.95
  stop_on_boxed_answer: ${STOP_ON_BOXED_ANSWER}
  stop_min_new_tokens: ${STOP_MIN_NEW_TOKENS}
  seed: ${seed}
YAML
}

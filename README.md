# DOPD: Disagreement-Aware On-Policy Distillation

DOPD trains a mathematical-reasoning student policy from its own on-policy
rollouts while concentrating teacher supervision on tokens where teacher and
student distributions disagree. The training objective combines GRPO with a
detached, token-weighted teacher-to-student KL loss:

```text
w_t = stopgrad(JS(P_T^t, P_S^t))
L_DOPD = sum_t m_t w_t KL(P_T^t || P_S^t) / sum_t m_t |w_t|
L = L_GRPO + lambda L_DOPD
```

The implementation includes uniform OPD, entropy weighting, JS weighting,
cosine and L2 alternatives, threshold and top-ratio sparsification, and reward
or advantage conditioning. Rollouts are generated directly by the current
student policy with Transformers; no vLLM server is required.

![DOPD pipeline](fig1.png)

**Method overview.** (A) The trainable student samples multiple on-policy
solutions and receives an exact-match group-relative reward. (B) A frozen
teacher and the current student score the same generated sequence; their
token-level Jensen--Shannon divergence is detached to form disagreement
weights. (C) DOPD applies the selected weights to teacher-to-student KL
distillation, optionally sparsifies them by a threshold or top ratio, and
updates only the student LoRA parameters through the joint GRPO and DOPD loss.

## Repository layout

```text
configs/                     Small smoke-run configurations
dopd/                        Training, losses, data, evaluation, and reporting
scripts/check_env.py         CUDA and Python-package inspection
scripts/test_repository.sh   Unit and static repository checks
scripts/download_models.sh   Model download helper
scripts/full_experiment/     From-scratch experiment pipeline
tests/                       Unit tests
environment.yml              Reproducible Conda environment
pyproject.toml               Package and test configuration
```

Generated checkpoints, predictions, tables, figures, and logs are ignored by
Git and written below `outputs/experiments/<RUN_TAG>/`.

## Environment

The validated binary stack is Linux x86-64, Python 3.10, PyTorch
`2.7.0+cu128`, CUDA 12.8, CXX11 ABI enabled, and flash-attn `2.8.3.post1`.
Create the Conda environment and install this repository:

```bash
conda env create -f environment.yml
conda activate dopd
python -m pip install -e . --no-deps
```

Install the precompiled flash-attn wheel separately. Its Python, PyTorch,
CUDA, and ABI tags must match the stack above:

```bash
python -m pip install --no-deps \
  /path/to/flash_attn-2.8.3.post1+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
```

The wheel is intentionally not stored in this repository. Verify both import
compatibility and a real FlashAttention CUDA kernel before training:

```bash
export RUN_TAG=environment_check
bash scripts/full_experiment/00_validate_environment.sh
```

Training defaults to `attn_implementation: sdpa` because it is the portable
backend across PyTorch builds. The validated flash-attn package remains part of
the target environment and is tested independently. Use
`ATTN_IMPLEMENTATION=flash_attention_2` only after a one-step model-level smoke
run succeeds on the target GPU and wheel build.

Some PyTorch CUDA 12.8 wheels omit an `sm_89` implementation of
`torch.multinomial`, even though other 4090 kernels are available. DOPD detects
that exact capability mismatch and uses an equivalent cumulative-distribution
categorical sampler for rollout generation. Set
`DOPD_CUDA_MULTINOMIAL_FALLBACK=0` to disable the compatibility path or `1` to
force it; the default is `auto`.

For users in mainland China, the scripts default to
`HF_ENDPOINT=https://hf-mirror.com`. Override `HF_ENDPOINT` when the mirror is
not appropriate. An authenticated `HF_TOKEN` avoids Hub rate limits.

## Repository tests

Run all unit and static checks from the repository root:

```bash
conda activate dopd
bash scripts/test_repository.sh
```

This command compiles the Python sources, runs pytest, validates every shell
script with `bash -n`, loads all checked-in YAML files, and generates then
parses a formal training configuration in a temporary directory. It does not
download models or start training.

## Smoke runs

The checked-in configs use 100 steps and are intended only to verify one
training path at a time:

```bash
python -m dopd.train --config configs/sft_gsm8k.yaml
python -m dopd.train_grpo --config configs/grpo_gsm8k.yaml
python -m dopd.train_dopd_grpo --config configs/dopd_gsm8k.yaml
python -m dopd.train_dopd_grpo --config configs/vanilla_opd_gsm8k.yaml
```

Use the pipeline below for the full experiment matrix.

## Full experiment from scratch

The default formal matrix uses training sizes `1000` and `2500`,
seeds `42`, `43`, and `44`, four student rollouts per prompt, and up to 256 new
tokens. It trains six main methods and the complete weighting, threshold,
top-ratio, reward, teacher-size, and student-size ablations. Every final
checkpoint is evaluated on GSM8K, MATH-500, SVAMP, and ASDiv.

If `TRAIN_SIZES_LIST` is already exported in your shell, refresh it with
`export TRAIN_SIZES_LIST="1000 2500"` before starting this matrix. The same
sizes are used for dataset manifests and the single-GPU and four-GPU main
training entry points. Ablations use `ABLATION_BASE_SIZE` (default `1000`).

Download and cache the four model variants used by this matrix:

```bash
conda activate dopd
bash scripts/download_models.sh
```

Run the entire matrix sequentially on one GPU:

```bash
export RUN_TAG=dopd_full_$(date +%Y%m%d_%H%M%S)
bash scripts/full_experiment/09_run_everything.sh
```

Run training and evaluation sharded over four GPUs:

```bash
export GPU_IDS_LIST="0 1 2 3"
export RUN_TAG=dopd_full_$(date +%Y%m%d_%H%M%S)
bash scripts/full_experiment/13_run_everything_4gpu.sh
```

Both all-in-one entry points require a new output location. They fail instead
of reusing a run directory, checkpoint, evaluation file, or log. They do not
enable skip-existing or partial-resume behavior, so all published results are
produced from the beginning under one `RUN_TAG`.

To execute stages manually, export one new `RUN_TAG` once and keep it unchanged
for every command:

```bash
export RUN_TAG=dopd_full_$(date +%Y%m%d_%H%M%S)
bash scripts/full_experiment/00_validate_environment.sh
bash scripts/full_experiment/01_download_models.sh
bash scripts/full_experiment/02_cache_datasets.sh
bash scripts/full_experiment/03_generate_manifests.sh
bash scripts/full_experiment/10_run_main_4gpu.sh
bash scripts/full_experiment/11_run_ablations_4gpu.sh
bash scripts/full_experiment/12_evaluate_4gpu.sh
bash scripts/full_experiment/07_aggregate_tables.sh
bash scripts/full_experiment/08_make_figures.sh
```

The single-GPU stage equivalents are `04_run_main_results.sh`,
`05_run_ablations.sh`, and `06_evaluate_all.sh`.

## Explicit overrides

Formal defaults can be overridden without editing code:

```bash
export SEEDS_LIST="42 43 44"
export TRAIN_SIZES_LIST="1000 2500"
export EVAL_DATASETS_LIST="gsm8k math500 svamp asdiv"
export SPEED_PROFILE=balanced       # safe, balanced, or fast
export ATTN_IMPLEMENTATION=sdpa      # portable default
export NUM_GENERATIONS=4
export MAX_NEW_TOKENS=256
export ABLATION_BASE_SIZE=1000
```

Reducing seeds, sizes, generations, output length, datasets, or the ablation
matrix changes the formal experiment and should be reported as such. Speed
profiles only change chunking, cache management, and gradient checkpointing;
they do not change the number of samples or rollouts.

## Outputs

```text
outputs/experiments/<RUN_TAG>/
  dataset_manifests/
  generated_configs/
  runs/<run_id>/
    resolved_config.yaml
    metrics.jsonl
    checkpoints/
    final/
    token_stats/
    eval/*.jsonl
    eval/*.summary.json
  tables/
  figures/
  logs/
```

Each method and seed receives a deterministic run ID inside the isolated
experiment directory. A collision is treated as an error, preventing an old
checkpoint from being mistaken for a new result.

## License and citation

No license file is included yet. Select a license before public distribution.
A citation record should be added after the accompanying paper has stable
publication metadata.

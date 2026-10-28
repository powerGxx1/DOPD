from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

import yaml


DistillMethod = Literal["vanilla_opd", "entropy_opd", "dopd"]
WeightMethod = Literal["all_token", "entropy", "js", "cosine", "l2"]
RewardMode = Literal["none", "positive", "full"]


@dataclass
class ModelConfig:
    teacher_name: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"
    student_name: str = "Qwen/Qwen2.5-0.5B"
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    trust_remote_code: bool = True
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass
class DataConfig:
    train_datasets: tuple[str, ...] = ("gsm8k",)
    eval_datasets: tuple[str, ...] = ("gsm8k",)
    gsm8k_name: str = "openai/gsm8k"
    gsm8k_config: str = "main"
    math_name: str = "EleutherAI/hendrycks_math"
    math_config: str | None = None
    math500_name: str = "HuggingFaceH4/MATH-500"
    svamp_name: str = "ChilleD/SVAMP"
    asdiv_name: str = "EleutherAI/asdiv"
    asdiv_config: str = "asdiv"
    max_train_samples: int = 1000
    max_eval_samples: int = 256
    seed: int = 42


@dataclass
class DistillationConfig:
    method: DistillMethod = "dopd"
    weight_method: WeightMethod = "js"
    temperature: float = 1.0
    js_threshold: float = 0.0
    topk_ratio: float = 1.0
    reward_mode: RewardMode = "positive"
    normalize_by: str = "weight"
    coefficient: float = 1.0


@dataclass
class TrainConfig:
    output_dir: str = "outputs/dopd_gsm8k"
    mode: str = "dopd"
    batch_size: int = 1
    num_generations: int = 4
    rollout_chunk_size: int = 1
    logit_chunk_size: int = 1
    max_prompt_length: int = 512
    max_new_tokens: int = 256
    max_steps: int = 100
    eval_batch_size: int = 1
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.0
    gradient_accumulation_steps: int = 1
    grpo_clip_epsilon: float = 0.2
    grpo_beta: float = 0.0
    log_every: int = 5
    save_every: int = 100
    empty_cache_every: int = 1
    empty_cache_between_chunks: bool = False
    generation_temperature: float = 0.7
    generation_top_p: float = 0.95
    stop_on_boxed_answer: bool = True
    stop_min_new_tokens: int = 8
    seed: int = 42


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    distill: DistillationConfig = field(default_factory=DistillationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _coerce_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    valid_fields = {f.name: f for f in fields(instance)}
    for key, value in values.items():
        if key not in valid_fields:
            raise KeyError(f"Unknown config key: {key}")
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge_dataclass(current, value)
        else:
            setattr(instance, key, _coerce_tuple(value))
    return instance


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    config = ExperimentConfig()
    if path is None:
        return config

    with Path(path).open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise TypeError("Config file must contain a YAML mapping.")
    return _merge_dataclass(config, payload)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_to_plain_dict(config), f, sort_keys=False)


def _to_plain_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: _to_plain_dict(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return list(value)
    return value

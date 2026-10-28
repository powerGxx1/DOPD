from __future__ import annotations

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ModelConfig


def load_tokenizer(model_name: str, trust_remote_code: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_teacher(config: ModelConfig):
    model = _load_causal_lm(config.teacher_name, config)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_student(config: ModelConfig):
    model = _load_causal_lm(config.student_name, config)
    if config.gradient_checkpointing:
        _enable_gradient_checkpointing(model)
    if config.use_lora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules),
        )
        model = get_peft_model(model, lora_config)
        if config.gradient_checkpointing:
            _enable_gradient_checkpointing(model)
        model.print_trainable_parameters()
    return model


def _load_causal_lm(model_name: str, config: ModelConfig):
    kwargs = {
        "torch_dtype": _torch_dtype(config.torch_dtype),
        "device_map": "auto",
        "trust_remote_code": config.trust_remote_code,
    }
    attn_impl = _attn_implementation(config.attn_implementation)
    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl
    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def _torch_dtype(name: str):
    name = name.lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _attn_implementation(value: str) -> str | None:
    value = value.lower()
    if value == "auto":
        try:
            import flash_attn  # noqa: F401

            return "flash_attention_2"
        except Exception:
            return "sdpa"
    if value in {"none", ""}:
        return None
    return value


def _enable_gradient_checkpointing(model) -> None:
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

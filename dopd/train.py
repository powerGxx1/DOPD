from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm.auto import tqdm

from .config import ExperimentConfig, load_config, save_config
from .data import load_training_data
from .distillation import compute_distillation_loss
from .models import load_student, load_teacher, load_tokenizer
from .rewards import batch_exact_match_rewards
from .sampling import cuda_multinomial_compatibility


def _configure_torch_runtime() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    mem_frac = os.environ.get("PER_PROCESS_GPU_MEMORY_FRACTION")
    if mem_frac is not None:
        try:
            torch.cuda.set_per_process_memory_fraction(float(mem_frac))
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dopd_gsm8k.yaml")
    parser.add_argument("--mode", default=None, choices=["sft", "vanilla_opd", "entropy_opd", "dopd"])
    args = parser.parse_args()

    config = load_config(args.config)
    if args.mode is not None:
        config.train.mode = args.mode
    train(config)


def train(config: ExperimentConfig) -> None:
    _configure_torch_runtime()
    set_seed(config.train.seed)
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "resolved_config.yaml")

    tokenizer = load_tokenizer(config.model.student_name, config.model.trust_remote_code)
    student = load_student(config.model)
    teacher = None if config.train.mode == "sft" else load_teacher(config.model)
    device = _model_device(student)

    dataset = load_training_data(config.data)
    optimizer = AdamW(
        (p for p in student.parameters() if p.requires_grad),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )

    student.train()
    step = 0
    metrics_path = output_dir / "metrics.jsonl"
    progress = tqdm(total=config.train.max_steps, desc=f"train:{config.train.mode}")
    while step < config.train.max_steps:
        for batch_rows in _iter_batches(dataset, config.train.batch_size):
            if config.train.mode == "sft":
                loss, metrics = _sft_step(student, tokenizer, batch_rows, config, device)
            else:
                assert teacher is not None
                loss, metrics = _opd_step(student, teacher, tokenizer, batch_rows, config, device)

            loss = loss / config.train.gradient_accumulation_steps
            loss.backward()
            if (step + 1) % config.train.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step += 1
            progress.update(1)
            if step % config.train.log_every == 0:
                _append_metrics(metrics_path, {"step": step, **metrics})
                progress.set_postfix({k: round(v, 4) for k, v in metrics.items()})
            if step % config.train.save_every == 0:
                student.save_pretrained(output_dir / f"checkpoint-{step}")
                tokenizer.save_pretrained(output_dir / f"checkpoint-{step}")
            if config.train.empty_cache_every > 0 and step % config.train.empty_cache_every == 0:
                _empty_cuda_cache()
            if step >= config.train.max_steps:
                break

    progress.close()
    student.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")


def _sft_step(student, tokenizer, rows: list[dict], config: ExperimentConfig, device: torch.device):
    texts = [f"{row['prompt']} {row['answer']}{tokenizer.eos_token}" for row in rows]
    prompts = [row["prompt"] for row in rows]
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=config.train.max_prompt_length + config.train.max_new_tokens,
        return_tensors="pt",
    ).to(device)
    labels = encoded["input_ids"].clone()
    prompt_lengths = _prompt_lengths(tokenizer, prompts, config).to(labels.device)
    text_lengths = encoded["attention_mask"].sum(dim=-1)
    seq_len = labels.shape[1]
    labels[encoded["attention_mask"] == 0] = -100
    for i, prompt_len in enumerate(prompt_lengths.tolist()):
        start = seq_len - int(text_lengths[i].item())
        labels[i, : start + prompt_len] = -100
    output = _forward(student, **encoded)
    loss = F.cross_entropy(
        output.logits[:, :-1].contiguous().view(-1, output.logits.size(-1)),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=-100,
    )
    return loss, {"loss": float(loss.detach().cpu())}


def _opd_step(student, teacher, tokenizer, rows: list[dict], config: ExperimentConfig, device: torch.device):
    prompts = [row["prompt"] for row in rows]
    answers = [row["answer"] for row in rows]
    prompts = [p for p in prompts for _ in range(config.train.num_generations)]
    answers = [a for a in answers for _ in range(config.train.num_generations)]
    group_size = config.train.num_generations

    encoded_prompts = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=config.train.max_prompt_length,
        return_tensors="pt",
    ).to(device)
    prompt_prefix_len = encoded_prompts["input_ids"].shape[1]

    with torch.no_grad(), cuda_multinomial_compatibility(device):
        generated = student.generate(
            **encoded_prompts,
            do_sample=True,
            temperature=config.train.generation_temperature,
            top_p=config.train.generation_top_p,
            max_new_tokens=config.train.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    attention_mask = (generated != tokenizer.pad_token_id).long()
    completions = [
        tokenizer.decode(generated[i, prompt_prefix_len:], skip_special_tokens=True)
        for i in range(generated.size(0))
    ]
    rewards = torch.tensor(
        batch_exact_match_rewards(completions, answers),
        device=device,
        dtype=torch.float32,
    )
    advantages = _group_advantages(rewards, group_size)

    loss_mask_full = torch.zeros_like(generated, dtype=torch.bool)
    loss_mask_full[:, prompt_prefix_len:] = attention_mask[:, prompt_prefix_len:].bool()
    token_loss_mask = loss_mask_full[:, 1:]

    with torch.no_grad():
        teacher_logits = _forward(teacher, input_ids=generated, attention_mask=attention_mask).logits[:, :-1, :]
    student_logits = _forward(student, input_ids=generated, attention_mask=attention_mask).logits[:, :-1, :]
    teacher_logits = teacher_logits.to(student_logits.device)

    result = compute_distillation_loss(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        loss_mask=token_loss_mask,
        method=config.distill.method,
        weight_method=config.distill.weight_method,
        temperature=config.distill.temperature,
        js_threshold=config.distill.js_threshold,
        topk_ratio=config.distill.topk_ratio,
        advantages=advantages,
        reward_mode=config.distill.reward_mode,
        normalize_by=config.distill.normalize_by,  # type: ignore[arg-type]
    )
    metrics = {
        "loss": float(result.loss.detach().cpu()),
        "reward": float(rewards.mean().detach().cpu()),
        "advantage": float(advantages.mean().detach().cpu()),
        "active_fraction": float(result.active_fraction.detach().cpu()),
        "mean_kl": float(result.mean_kl.detach().cpu()),
        "mean_js": float(result.mean_js.detach().cpu()),
    }
    return result.loss, metrics


def _group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    if group_size <= 1:
        return rewards
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True).clamp_min(1.0e-6)
    return ((grouped - mean) / std).view(-1)


def _prompt_lengths(tokenizer, prompts: list[str], config: ExperimentConfig) -> torch.Tensor:
    encoded = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=config.train.max_prompt_length,
        return_tensors="pt",
    )
    return encoded["attention_mask"].sum(dim=-1)


def _iter_batches(dataset, batch_size: int):
    batch = []
    for row in dataset:
        batch.append(row)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _append_metrics(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


def _forward(model, **kwargs):
    try:
        return model(**kwargs, use_cache=False)
    except TypeError:
        return model(**kwargs)


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()

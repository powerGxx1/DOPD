from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import StoppingCriteria, StoppingCriteriaList
from tqdm.auto import tqdm

from .config import ExperimentConfig, load_config, save_config
from .data import load_training_data
from .distillation import compute_distillation_loss
from .models import load_student, load_teacher, load_tokenizer
from .rewards import batch_exact_match_rewards
from .sampling import cuda_multinomial_compatibility


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(load_config(args.config))


def train(config: ExperimentConfig) -> None:
    _configure_torch_runtime()
    set_seed(config.train.seed)
    output_dir = Path(config.train.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    token_stats_dir = output_dir / "token_stats"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "resolved_config.yaml")

    tokenizer = load_tokenizer(config.model.student_name, config.model.trust_remote_code)
    student = load_student(config.model)
    teacher = None
    if config.train.mode not in {"grpo", "sft"}:
        teacher = load_teacher(config.model)

    dataset = load_training_data(config.data)
    optimizer = AdamW(
        (p for p in student.parameters() if p.requires_grad),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )

    step = 0
    metrics_path = output_dir / "metrics.jsonl"
    progress = tqdm(total=config.train.max_steps, desc=f"train:{config.train.mode}")
    while step < config.train.max_steps:
        for rows in _iter_batches(dataset, config.train.batch_size):
            started = time.time()
            loss, metrics, token_payload = _grpo_step(
                student,
                teacher,
                tokenizer,
                rows,
                config,
            )
            loss = loss / config.train.gradient_accumulation_steps
            loss.backward()
            if (step + 1) % config.train.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step += 1
            metrics["step"] = step
            metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
            metrics["tokens_per_second"] = metrics.pop("num_tokens") / max(time.time() - started, 1.0e-6)
            metrics.update(_memory_metrics())

            if step % config.train.log_every == 0:
                _append_jsonl(metrics_path, metrics)
                if token_payload is not None:
                    token_stats_dir.mkdir(parents=True, exist_ok=True)
                    token_payload["step"] = step
                    _append_jsonl(token_stats_dir / "heatmap_examples.jsonl", token_payload)
                    _append_jsonl(token_stats_dir / "token_weights.jsonl", _token_weight_payload(token_payload))
                progress.set_postfix({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
            if step % config.train.save_every == 0:
                save_path = checkpoint_dir / f"checkpoint-{step}"
                student.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)
            if config.train.empty_cache_every > 0 and step % config.train.empty_cache_every == 0:
                _empty_cuda_cache()
            progress.update(1)
            if step >= config.train.max_steps:
                break

    progress.close()
    student.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")


def _grpo_step(
    student,
    teacher,
    tokenizer,
    rows: list[dict],
    config: ExperimentConfig,
):
    device = next(student.parameters()).device
    prompts = [row["prompt"] for row in rows]
    answers = [row["answer"] for row in rows]
    prompts = [p for p in prompts for _ in range(config.train.num_generations)]
    answers = [a for a in answers for _ in range(config.train.num_generations)]
    group_size = config.train.num_generations

    encoded = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=config.train.max_prompt_length,
        return_tensors="pt",
    ).to(device)
    prompt_len = encoded["input_ids"].shape[1]

    student.eval()
    generated = _generate_chunked(student, encoded, tokenizer, config)
    completions = [
        tokenizer.decode(generated[i, prompt_len:], skip_special_tokens=True)
        for i in range(generated.size(0))
    ]
    student.train()

    attention_mask = (generated != tokenizer.pad_token_id).long()
    rewards = torch.tensor(
        batch_exact_match_rewards(completions, answers),
        device=device,
        dtype=torch.float32,
    )
    advantages = _group_advantages(rewards, group_size)

    loss_mask_full = torch.zeros_like(generated, dtype=torch.bool)
    loss_mask_full[:, prompt_len:] = attention_mask[:, prompt_len:].bool()
    token_mask = loss_mask_full[:, 1:]

    token_count = token_mask.sum().clamp_min(1)
    grpo_numerator = torch.zeros((), device=device)
    ref_kl_numerator = torch.zeros((), device=device)
    distill_numerator = torch.zeros((), device=device)
    distill_normalizer = torch.zeros((), device=device)
    distill_kl_sum = torch.zeros((), device=device)
    distill_js_sum = torch.zeros((), device=device)
    distill_active_count = torch.zeros((), device=device)
    distill_valid_count = torch.zeros((), device=device)
    token_payload = None
    chunk_size = _positive_chunk_size(config.train.logit_chunk_size, generated.size(0))

    for start, end in _chunk_ranges(generated.size(0), chunk_size):
        chunk_input_ids = generated[start:end]
        chunk_attention_mask = attention_mask[start:end]
        chunk_token_mask = token_mask[start:end]
        chunk_advantages = advantages[start:end]

        student_logits_full = _forward_logits(student, chunk_input_ids, chunk_attention_mask)
        student_logits = student_logits_full[:, :-1, :]
        new_logprobs = _selected_logprobs(student_logits, chunk_input_ids[:, 1:])
        old_logprobs = new_logprobs.detach()
        grpo_numerator = grpo_numerator + _grpo_loss_numerator(
            new_logprobs=new_logprobs,
            old_logprobs=old_logprobs,
            advantages=chunk_advantages,
            token_mask=chunk_token_mask,
            clip_epsilon=config.train.grpo_clip_epsilon,
        )
        ref_kl_numerator = ref_kl_numerator + ((new_logprobs - old_logprobs).pow(2) * chunk_token_mask).sum()

        if teacher is not None:
            with torch.inference_mode():
                teacher_logits_full = _forward_logits(teacher, chunk_input_ids, chunk_attention_mask)
            teacher_logits = teacher_logits_full[:, :-1, :].to(student_logits.device)
            del teacher_logits_full
            distill = compute_distillation_loss(
                teacher_logits=teacher_logits,
                student_logits=student_logits,
                loss_mask=chunk_token_mask,
                method=config.distill.method,
                weight_method=config.distill.weight_method,
                temperature=config.distill.temperature,
                js_threshold=config.distill.js_threshold,
                topk_ratio=config.distill.topk_ratio,
                advantages=chunk_advantages,
                reward_mode=config.distill.reward_mode,
                normalize_by=config.distill.normalize_by,  # type: ignore[arg-type]
            )
            distill_numerator = distill_numerator + distill.loss_numerator
            distill_normalizer = distill_normalizer + distill.normalizer.detach()
            distill_kl_sum = distill_kl_sum + distill.kl_sum
            distill_js_sum = distill_js_sum + distill.js_sum
            distill_active_count = distill_active_count + distill.active_count
            distill_valid_count = distill_valid_count + distill.valid_count
            if token_payload is None:
                token_payload = _token_payload(
                    tokenizer=tokenizer,
                    token_ids=chunk_input_ids[:, 1:],
                    token_mask=chunk_token_mask,
                    distill=distill,
                    sample_offset=start,
                )

            del teacher_logits, distill

        del student_logits_full, student_logits, old_logprobs, new_logprobs
        if config.train.empty_cache_between_chunks:
            _empty_cuda_cache()

    grpo_loss = grpo_numerator / token_count
    ref_kl = ref_kl_numerator / token_count
    rl_loss = grpo_loss + config.train.grpo_beta * ref_kl
    distill_loss = distill_numerator / distill_normalizer.clamp_min(1.0)
    distill_metrics = {
        "mean_kl": 0.0,
        "mean_js": 0.0,
        "active_token_fraction": 0.0,
    }
    if teacher is not None:
        valid_count = distill_valid_count.clamp_min(1.0)
        distill_metrics = {
            "mean_kl": float((distill_kl_sum / valid_count).detach().cpu()),
            "mean_js": float((distill_js_sum / valid_count).detach().cpu()),
            "active_token_fraction": float((distill_active_count / valid_count).detach().cpu()),
        }

    total_loss = rl_loss + config.distill.coefficient * distill_loss
    metrics = {
        "train_loss": float(total_loss.detach().cpu()),
        "rl_loss": float(rl_loss.detach().cpu()),
        "distill_loss": float(distill_loss.detach().cpu()),
        "reward_mean": float(rewards.mean().detach().cpu()),
        "reward_std": float(rewards.std(unbiased=False).detach().cpu()),
        "advantage_mean": float(advantages.mean().detach().cpu()),
        "advantage_std": float(advantages.std(unbiased=False).detach().cpu()),
        "grpo_ref_kl": float(ref_kl.detach().cpu()),
        "num_tokens": int(token_mask.sum().detach().cpu()),
        **distill_metrics,
    }
    return total_loss, metrics, token_payload


def _selected_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def _generate_chunked(student, encoded, tokenizer, config: ExperimentConfig) -> torch.Tensor:
    input_ids = encoded["input_ids"]
    chunk_size = _positive_chunk_size(config.train.rollout_chunk_size, input_ids.shape[0])
    generated_chunks: list[torch.Tensor] = []

    device = input_ids.device
    with torch.inference_mode(), cuda_multinomial_compatibility(device):
        for start, end in _chunk_ranges(input_ids.shape[0], chunk_size):
            chunk = {key: value[start:end] for key, value in encoded.items()}
            stopping_criteria = _build_stopping_criteria(
                tokenizer=tokenizer,
                prompt_length=chunk["input_ids"].shape[1],
                config=config,
            )
            generated = student.generate(
                **chunk,
                do_sample=True,
                temperature=config.train.generation_temperature,
                top_p=config.train.generation_top_p,
                max_new_tokens=config.train.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                stopping_criteria=stopping_criteria,
            )
            generated_chunks.append(generated)
            if config.train.empty_cache_between_chunks:
                _empty_cuda_cache()

    max_len = max(chunk.shape[1] for chunk in generated_chunks)
    padded = []
    for chunk in generated_chunks:
        if chunk.shape[1] == max_len:
            padded.append(chunk)
            continue
        pad_width = max_len - chunk.shape[1]
        padding = torch.full(
            (chunk.shape[0], pad_width),
            tokenizer.pad_token_id,
            dtype=chunk.dtype,
            device=chunk.device,
        )
        padded.append(torch.cat([chunk, padding], dim=1))
    return torch.cat(padded, dim=0)


def _forward_logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    try:
        return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    except TypeError:
        return model(input_ids=input_ids, attention_mask=attention_mask).logits


def _positive_chunk_size(value: int, total: int) -> int:
    if value <= 0:
        return total
    return max(1, min(value, total))


def _chunk_ranges(total: int, chunk_size: int):
    for start in range(0, total, chunk_size):
        yield start, min(start + chunk_size, total)


def _build_stopping_criteria(tokenizer, prompt_length: int, config: ExperimentConfig):
    if not config.train.stop_on_boxed_answer:
        return None
    return StoppingCriteriaList(
        [
            BoxedAnswerStoppingCriteria(
                tokenizer=tokenizer,
                prompt_length=prompt_length,
                min_new_tokens=config.train.stop_min_new_tokens,
            )
        ]
    )


class BoxedAnswerStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length: int, min_new_tokens: int = 8):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.min_new_tokens = max(0, min_new_tokens)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[1] - self.prompt_length < self.min_new_tokens:
            return False
        for row in input_ids:
            text = self.tokenizer.decode(row[self.prompt_length :], skip_special_tokens=True)
            if "\\boxed{" not in text:
                return False
            after_box = text.rsplit("\\boxed{", 1)[-1]
            if "}" not in after_box:
                return False
        return True


def _grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    return _grpo_loss_numerator(new_logprobs, old_logprobs, advantages, token_mask, clip_epsilon) / token_mask.sum().clamp_min(1.0)


def _grpo_loss_numerator(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    adv = advantages[:, None].to(new_logprobs.dtype)
    ratio = torch.exp(new_logprobs - old_logprobs.detach())
    unclipped = ratio * adv
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    clipped = clipped_ratio * adv
    objective = torch.where(adv >= 0, torch.minimum(unclipped, clipped), torch.maximum(unclipped, clipped))
    mask = token_mask.to(new_logprobs.dtype)
    return -(objective * mask).sum()


def _group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    if group_size <= 1:
        return rewards
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True, unbiased=False).clamp_min(1.0e-6)
    return ((grouped - mean) / std).view(-1)


def _iter_batches(dataset, batch_size: int):
    batch = []
    for row in dataset:
        batch.append(row)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _token_payload(
    tokenizer,
    token_ids: torch.Tensor,
    token_mask: torch.Tensor,
    distill,
    sample_offset: int = 0,
    max_tokens: int = 160,
) -> dict | None:
    valid_rows = (token_mask.sum(dim=1) > 0).nonzero(as_tuple=False).flatten()
    if valid_rows.numel() == 0:
        return None

    row_idx = int(valid_rows[0].detach().cpu())
    valid_idx = token_mask[row_idx].nonzero(as_tuple=False).flatten()[:max_tokens]
    ids = token_ids[row_idx, valid_idx].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)

    return {
        "sample_index": sample_offset + row_idx,
        "tokens": tokens,
        "kl": distill.token_kl[row_idx, valid_idx].detach().float().cpu().tolist(),
        "js": distill.token_js[row_idx, valid_idx].detach().float().cpu().tolist(),
        "weights": distill.weights[row_idx, valid_idx].detach().float().cpu().tolist(),
    }


def _token_weight_payload(token_payload: dict) -> dict:
    return {
        "step": token_payload["step"],
        "sample_index": token_payload["sample_index"],
        "kl": token_payload["kl"],
        "js": token_payload["js"],
        "weights": token_payload["weights"],
    }


def _memory_metrics() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"gpu_memory_allocated": 0.0, "gpu_memory_reserved": 0.0}
    return {
        "gpu_memory_allocated": float(torch.cuda.memory_allocated() / 1024**3),
        "gpu_memory_reserved": float(torch.cuda.memory_reserved() / 1024**3),
    }


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _configure_torch_runtime() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    # Limit per-process GPU memory when running multiple workers on one GPU
    import os as _os
    mem_frac = _os.environ.get("PER_PROCESS_GPU_MEMORY_FRACTION")
    if mem_frac is not None:
        try:
            torch.cuda.set_per_process_memory_fraction(float(mem_frac))
        except Exception:
            pass


def _append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()

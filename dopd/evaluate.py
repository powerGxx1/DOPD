from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import DataConfig
from .data import load_eval_data
from .rewards import exact_match_reward, extract_answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "math500", "svamp", "asdiv", "math"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=-1)
    args = parser.parse_args()
    evaluate(
        checkpoint=args.checkpoint,
        dataset_name=args.dataset,
        output=args.output,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )


def evaluate(
    *,
    checkpoint: str,
    dataset_name: str,
    output: str,
    max_new_tokens: int = 256,
    batch_size: int = 1,
    max_samples: int = -1,
) -> dict:
    model, tokenizer = _load_eval_model(checkpoint)
    data_config = DataConfig(eval_datasets=(dataset_name,), max_eval_samples=max_samples)
    dataset = load_eval_data(data_config)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    correct = 0
    total = 0
    with output_path.open("w", encoding="utf-8") as f:
        for start in tqdm(range(0, len(dataset), batch_size), desc=f"eval:{dataset_name}"):
            rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            prompts = [row["prompt"] for row in rows]
            encoded = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(model.device)
            prompt_len = encoded["input_ids"].shape[1]
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for row_idx, row in enumerate(rows):
                prediction = tokenizer.decode(generated[row_idx, prompt_len:], skip_special_tokens=True)
                is_correct = exact_match_reward(prediction, row["answer"]) == 1.0
                correct += int(is_correct)
                total += 1
                payload = {
                    "id": row.get("id", f"{dataset_name}/{total - 1}"),
                    "dataset": row["dataset"],
                    "prompt": row["prompt"],
                    "gold": row["answer"],
                    "prediction": prediction,
                    "extracted": extract_answer(prediction),
                    "correct": is_correct,
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    summary = {"dataset": dataset_name, "total": total, "correct": correct, "accuracy": correct / max(total, 1)}
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _load_eval_model(checkpoint: str):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    try:
        model = AutoPeftModelForCausalLM.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    return model, tokenizer


if __name__ == "__main__":
    main()

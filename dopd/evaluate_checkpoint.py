from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .config import DataConfig
from .data import load_eval_data
from .evaluate import _load_eval_model
from .rewards import exact_match_reward, extract_answer

EVAL_DATASETS = ("gsm8k", "math500", "svamp", "asdiv", "math")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--datasets", nargs="+", choices=EVAL_DATASETS, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume-partial", action="store_true")
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint=args.checkpoint,
        datasets=args.datasets,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        skip_existing=args.skip_existing,
        resume_partial=args.resume_partial,
    )


def evaluate_checkpoint(
    *,
    checkpoint: str,
    datasets: list[str],
    output_dir: str,
    max_new_tokens: int = 256,
    batch_size: int = 1,
    max_samples: int = -1,
    skip_existing: bool = False,
    resume_partial: bool = False,
) -> list[dict]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pending = []
    for dataset_name in datasets:
        summary_path = output_path / f"{dataset_name}.jsonl.summary.json"
        if skip_existing and summary_path.exists() and summary_path.stat().st_size > 0:
            print(f"skip existing: {summary_path}")
            continue
        pending.append(dataset_name)

    if not pending:
        return []

    model, tokenizer = _load_eval_model(checkpoint)
    summaries = []
    for dataset_name in pending:
        summaries.append(
            _evaluate_loaded_model(
                model=model,
                tokenizer=tokenizer,
                dataset_name=dataset_name,
                output=output_path / f"{dataset_name}.jsonl",
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                max_samples=max_samples,
                resume_partial=resume_partial,
            )
        )
    return summaries


def _evaluate_loaded_model(
    *,
    model,
    tokenizer,
    dataset_name: str,
    output: Path,
    max_new_tokens: int,
    batch_size: int,
    max_samples: int,
    resume_partial: bool = False,
) -> dict:
    data_config = DataConfig(eval_datasets=(dataset_name,), max_eval_samples=max_samples)
    dataset = load_eval_data(data_config)
    output.parent.mkdir(parents=True, exist_ok=True)

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    existing = _load_partial_records(output) if resume_partial else []
    _validate_partial_records(existing, dataset, dataset_name)
    correct = sum(int(bool(record.get("correct"))) for record in existing)
    total = len(existing)

    if total:
        print(f"resume partial: {output} ({total}/{len(dataset)})")

    mode = "a" if total else "w"
    with output.open(mode, encoding="utf-8") as f:
        progress = tqdm(total=len(dataset), initial=total, desc=f"eval:{dataset_name}")
        for start in range(total, len(dataset), batch_size):
            rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            prompts = [row["prompt"] for row in rows]
            encoded = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(model.device)
            prompt_len = encoded["input_ids"].shape[1]
            with torch.inference_mode():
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
            f.flush()
            progress.update(len(rows))
        progress.close()

    summary = {
        "dataset": dataset_name,
        "total": total,
        "correct": correct,
        "accuracy": correct / max(total, 1),
    }
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _load_partial_records(output: Path) -> list[dict]:
    if not output.exists() or output.stat().st_size == 0:
        return []

    lines = output.read_text(encoding="utf-8").splitlines()
    records: list[dict] = []
    for line_index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            is_last_nonempty = not any(candidate.strip() for candidate in lines[line_index + 1 :])
            if not is_last_nonempty:
                raise RuntimeError(
                    f"Malformed JSONL record in {output} at line {line_index + 1}."
                ) from exc
            print(f"discard truncated final record: {output}:{line_index + 1}")
            break

    normalized = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    if normalized != output.read_text(encoding="utf-8"):
        output.write_text(normalized, encoding="utf-8")
    return records


def _validate_partial_records(records: list[dict], dataset, dataset_name: str) -> None:
    if len(records) > len(dataset):
        raise RuntimeError(
            f"Partial output has {len(records)} records but {dataset_name} has only {len(dataset)} rows."
        )

    for index, record in enumerate(records):
        row = dataset[index]
        expected_id = row.get("id", f"{dataset_name}/{index}")
        actual_id = record.get("id")
        if actual_id != expected_id:
            raise RuntimeError(
                "Partial evaluation is not a prefix of the current dataset: "
                f"{dataset_name} row {index} expects id={expected_id!r}, got {actual_id!r}."
            )


if __name__ == "__main__":
    main()

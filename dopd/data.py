from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from datasets import Dataset, concatenate_datasets, load_dataset

from .config import DataConfig


MATH_PROMPT = (
    "Solve the following math problem. Show the reasoning and put the final "
    "answer in \\boxed{{}}.\n\nProblem:\n{question}\n\nSolution:"
)

MATH_CONFIGS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def build_prompt(question: str) -> str:
    return MATH_PROMPT.format(question=question.strip())


def load_training_data(config: DataConfig) -> Dataset:
    datasets = [_load_named_dataset(name, "train", config) for name in config.train_datasets]
    dataset = datasets[0] if len(datasets) == 1 else concatenate_datasets(datasets)
    dataset = dataset.shuffle(seed=config.seed)
    if config.max_train_samples > 0:
        dataset = dataset.select(range(min(config.max_train_samples, len(dataset))))
    return dataset


def load_eval_data(config: DataConfig) -> Dataset:
    datasets = [_load_named_dataset(name, "test", config) for name in config.eval_datasets]
    dataset = datasets[0] if len(datasets) == 1 else concatenate_datasets(datasets)
    if config.max_eval_samples > 0:
        dataset = dataset.select(range(min(config.max_eval_samples, len(dataset))))
    return dataset


def _load_named_dataset(name: str, split: str, config: DataConfig) -> Dataset:
    name = name.lower()
    if name == "gsm8k":
        return _load_gsm8k(split, config)
    if name == "math":
        return _load_math(split, config)
    if name == "math500":
        return _load_math500(config)
    if name == "svamp":
        return _load_svamp(config)
    if name == "asdiv":
        return _load_asdiv(config)
    raise ValueError(f"Unsupported dataset: {name}")


def _load_gsm8k(split: str, config: DataConfig) -> Dataset:
    raw = load_dataset(config.gsm8k_name, config.gsm8k_config, split=split)

    def convert(row: dict, idx: int) -> dict:
        return {
            "id": f"gsm8k/{split}/{idx}",
            "prompt": build_prompt(row["question"]),
            "question": row["question"],
            "answer": row["answer"],
            "dataset": "gsm8k",
        }

    return raw.map(convert, with_indices=True, remove_columns=raw.column_names)


def _load_math(split: str, config: DataConfig) -> Dataset:
    hf_split = "train" if split == "train" else "test"
    if config.math_config:
        raws = [load_dataset(config.math_name, config.math_config, split=hf_split)]
    else:
        raws = [load_dataset(config.math_name, name, split=hf_split) for name in MATH_CONFIGS]
    raw = raws[0] if len(raws) == 1 else concatenate_datasets(raws)

    def convert(row: dict, idx: int) -> dict:
        question = _first_present(row, ("problem", "question", "prompt"))
        answer = _first_present(row, ("solution", "answer", "final_answer"))
        return {
            "id": f"math/{hf_split}/{idx}",
            "prompt": build_prompt(question),
            "question": question,
            "answer": answer,
            "dataset": "math",
        }

    return raw.map(convert, with_indices=True, remove_columns=raw.column_names)


def _load_math500(config: DataConfig) -> Dataset:
    raw = _load_first_available(
        candidates=[(config.math500_name, None, "test"), (config.math500_name, None, "train")]
    )

    def convert(row: dict, idx: int) -> dict:
        question = _first_present(row, ("problem", "question", "prompt"))
        answer = _first_present(row, ("answer", "solution", "final_answer"))
        return {
            "id": f"math500/test/{idx}",
            "prompt": build_prompt(question),
            "question": question,
            "answer": answer,
            "dataset": "math500",
        }

    return raw.map(convert, with_indices=True, remove_columns=raw.column_names)


def _load_svamp(config: DataConfig) -> Dataset:
    raw = _load_first_available(
        candidates=[(config.svamp_name, None, "test"), (config.svamp_name, None, "train")]
    )

    def convert(row: dict, idx: int) -> dict:
        body = _first_present(row, ("Body", "body", "context", "Context", "question", "Question"))
        question = _first_present(row, ("Question", "question", "Problem", "problem"))
        if question == body:
            full_question = question
        else:
            full_question = f"{body}\n{question}"
        answer = _first_present(row, ("Answer", "answer", "target", "label"))
        return {
            "id": f"svamp/test/{idx}",
            "prompt": build_prompt(full_question),
            "question": full_question,
            "answer": answer,
            "dataset": "svamp",
        }

    return raw.map(convert, with_indices=True, remove_columns=raw.column_names)


def _load_asdiv(config: DataConfig) -> Dataset:
    raw = _load_first_available(
        candidates=[
            (config.asdiv_name, config.asdiv_config, "validation"),
            (config.asdiv_name, config.asdiv_config, "test"),
            (config.asdiv_name, config.asdiv_config, "train"),
            (config.asdiv_name, None, "validation"),
            (config.asdiv_name, None, "test"),
            (config.asdiv_name, None, "train"),
        ]
    )

    def convert(row: dict, idx: int) -> dict:
        body = _optional_first_present(row, ("body", "Body", "context", "Context"))
        question = _first_present(row, ("question", "Question", "problem", "Problem"))
        full_question = f"{body}\n{question}" if body and body not in question else question
        answer = _first_present(row, ("answer", "Answer", "answers", "target", "label"))
        return {
            "id": f"asdiv/test/{idx}",
            "prompt": build_prompt(full_question),
            "question": full_question,
            "answer": answer,
            "dataset": "asdiv",
        }

    return raw.map(convert, with_indices=True, remove_columns=raw.column_names)


def _load_first_available(candidates: list[tuple[str, str | None, str]]) -> Dataset:
    errors: list[str] = []
    for name, config, split in candidates:
        try:
            if config is None:
                return load_dataset(name, split=split)
            return load_dataset(name, config, split=split)
        except Exception as exc:
            errors.append(f"{name} config={config} split={split}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No dataset candidate could be loaded:\n" + "\n".join(errors))


def _first_present(row: dict, keys: Iterable[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None:
            return _stringify_answer(value)
    raise KeyError(f"None of the expected keys exist: {tuple(keys)}")


def _optional_first_present(row: dict, keys: Iterable[str]) -> str | None:
    for key in keys:
        value = row.get(key)
        if value is not None:
            return _stringify_answer(value)
    return None


def _stringify_answer(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)

from __future__ import annotations

import re
from collections.abc import Iterable


BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_answer(text: str) -> str:
    boxed = BOXED_RE.findall(text)
    if boxed:
        return normalize_answer(boxed[-1])

    numbers = NUMBER_RE.findall(text)
    if numbers:
        return normalize_answer(numbers[-1])

    marker = "####"
    if marker in text:
        return normalize_answer(text.split(marker)[-1])
    return normalize_answer(text)


def normalize_answer(text: str) -> str:
    text = text.strip()
    text = text.replace(",", "")
    text = text.replace("$", "")
    text = text.replace("\\,", "")
    text = text.replace("\\%", "%")
    text = re.sub(r"\s+", " ", text)
    return text.strip().rstrip(".")


def exact_match_reward(completion: str, answer: str) -> float:
    pred = extract_answer(completion)
    gold = extract_answer(answer)
    return 1.0 if pred == gold and pred != "" else 0.0


def batch_exact_match_rewards(
    completions: Iterable[str],
    answers: Iterable[str],
) -> list[float]:
    return [exact_match_reward(c, a) for c, a in zip(completions, answers, strict=True)]

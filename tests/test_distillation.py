from __future__ import annotations

import torch

from dopd.distillation import compute_distillation_loss, token_js_divergence
from dopd.sampling import categorical_sample


def test_js_is_near_zero_for_equal_logits() -> None:
    logits = torch.randn(2, 3, 5)
    js = token_js_divergence(logits, logits)
    assert torch.allclose(js, torch.zeros_like(js), atol=1e-6)


def test_dopd_threshold_disables_low_js_tokens() -> None:
    teacher = torch.tensor([[[5.0, 0.0], [0.0, 5.0]]])
    student = torch.tensor([[[5.0, 0.0], [5.0, 0.0]]])
    mask = torch.ones(1, 2)
    out = compute_distillation_loss(
        teacher,
        student,
        mask,
        method="dopd",
        js_threshold=0.1,
        reward_mode="none",
    )
    assert out.weights[0, 0].item() == 0.0
    assert out.weights[0, 1].item() > 0.0
    assert out.active_fraction.item() == 0.5


def test_topk_keeps_only_requested_fraction() -> None:
    teacher = torch.tensor([[[5.0, 0.0], [0.0, 5.0], [0.0, 5.0], [0.0, 5.0]]])
    student = torch.tensor([[[5.0, 0.0], [5.0, 0.0], [5.0, 0.0], [5.0, 0.0]]])
    mask = torch.ones(1, 4)
    out = compute_distillation_loss(
        teacher,
        student,
        mask,
        method="dopd",
        topk_ratio=0.5,
        reward_mode="none",
    )
    assert int((out.weights > 0).sum().item()) == 2


def test_cosine_and_l2_weight_methods_are_supported() -> None:
    teacher = torch.tensor([[[5.0, 0.0], [0.0, 5.0]]])
    student = torch.tensor([[[4.0, 1.0], [5.0, 0.0]]])
    mask = torch.ones(1, 2)

    cosine = compute_distillation_loss(
        teacher,
        student,
        mask,
        method="dopd",
        weight_method="cosine",
        reward_mode="none",
    )
    l2 = compute_distillation_loss(
        teacher,
        student,
        mask,
        method="dopd",
        weight_method="l2",
        reward_mode="none",
    )

    assert cosine.weights.shape == mask.shape
    assert l2.weights.shape == mask.shape
    assert torch.all(cosine.weights >= 0)
    assert torch.all(l2.weights >= 0)


def test_categorical_sample_returns_valid_indices() -> None:
    probs = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    sampled = categorical_sample(probs)
    assert sampled.tolist() == [[1], [0]]

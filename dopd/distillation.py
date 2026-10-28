from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal

import torch
import torch.nn.functional as F

WeightMethod = Literal["vanilla_opd", "entropy_opd", "dopd", "all_token", "entropy", "js", "cosine", "l2"]
RewardMode = Literal["none", "positive", "full"]


@dataclass
class DOPDOutput:
    loss: torch.Tensor
    token_kl: torch.Tensor
    token_js: torch.Tensor
    weights: torch.Tensor
    active_fraction: torch.Tensor
    mean_kl: torch.Tensor
    mean_js: torch.Tensor
    loss_numerator: torch.Tensor
    normalizer: torch.Tensor
    kl_sum: torch.Tensor
    js_sum: torch.Tensor
    active_count: torch.Tensor
    valid_count: torch.Tensor


def token_kl_divergence(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Token-wise KL(P_teacher || P_student), returned as [batch, seq]."""
    teacher_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_logp = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_p = teacher_logp.exp()
    return (teacher_p * (teacher_logp - student_logp)).sum(dim=-1) * (temperature**2)


def token_js_divergence(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 1.0,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Token-wise Jensen-Shannon divergence, returned as [batch, seq]."""
    teacher_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_logp = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_p = teacher_logp.exp()
    student_p = student_logp.exp()
    mixture = 0.5 * (teacher_p + student_p)
    mixture_logp = mixture.clamp_min(eps).log()
    teacher_kl = (teacher_p * (teacher_logp - mixture_logp)).sum(dim=-1)
    student_kl = (student_p * (student_logp - mixture_logp)).sum(dim=-1)
    return 0.5 * (teacher_kl + student_kl)


def token_entropy_weight(
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    teacher_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    teacher_p = teacher_logp.exp()
    entropy = -(teacher_p * teacher_logp).sum(dim=-1)
    return torch.exp(-entropy)


def token_cosine_distance(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    teacher_p = F.softmax(teacher_logits / temperature, dim=-1)
    student_p = F.softmax(student_logits / temperature, dim=-1)
    return 1.0 - F.cosine_similarity(teacher_p, student_p, dim=-1).clamp(-1.0, 1.0)


def token_l2_distance(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    teacher_p = F.softmax(teacher_logits / temperature, dim=-1)
    student_p = F.softmax(student_logits / temperature, dim=-1)
    return torch.linalg.vector_norm(teacher_p - student_p, ord=2, dim=-1)


def compute_distillation_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    method: WeightMethod = "dopd",
    weight_method: WeightMethod | None = None,
    temperature: float = 1.0,
    js_threshold: float = 0.0,
    topk_ratio: float = 1.0,
    advantages: torch.Tensor | None = None,
    reward_mode: RewardMode = "positive",
    normalize_by: Literal["weight", "token"] = "weight",
) -> DOPDOutput:
    """Compute vanilla OPD, entropy-weighted OPD, or DOPD loss.

    Shapes:
        teacher_logits/student_logits: [batch, seq, vocab]
        loss_mask: [batch, seq], where 1 means the generated/answer token participates
        advantages: optional [batch] or [batch, seq]
    """
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher_logits and student_logits must have the same shape.")
    if teacher_logits.shape[:2] != loss_mask.shape:
        raise ValueError("loss_mask must match the first two logit dimensions.")

    valid_mask = loss_mask.to(dtype=torch.bool)
    token_kl = token_kl_divergence(teacher_logits, student_logits, temperature)
    token_js = token_js_divergence(teacher_logits, student_logits, temperature)

    selected_weight = _resolve_weight_method(method, weight_method)
    if selected_weight == "all_token":
        weights = torch.ones_like(token_kl)
    elif selected_weight == "entropy":
        weights = token_entropy_weight(teacher_logits, temperature).detach()
    elif selected_weight == "js":
        weights = token_js.detach()
    elif selected_weight == "cosine":
        weights = token_cosine_distance(teacher_logits, student_logits, temperature).detach()
    elif selected_weight == "l2":
        weights = token_l2_distance(teacher_logits, student_logits, temperature).detach()
    else:
        raise ValueError(f"Unknown distillation weight method: {selected_weight}")

    weights = _apply_js_threshold(weights, token_js, js_threshold)
    weights = _apply_topk(weights, valid_mask, topk_ratio)
    weights = weights * valid_mask.to(weights.dtype)
    weights = _apply_reward(weights, advantages, reward_mode)

    weighted = weights * token_kl
    if normalize_by == "token":
        denom = valid_mask.to(token_kl.dtype).sum().clamp_min(1.0)
    elif normalize_by == "weight":
        denom = weights.detach().abs().sum().clamp_min(1.0)
    else:
        raise ValueError("normalize_by must be 'weight' or 'token'.")

    loss_numerator = weighted.sum()
    loss = loss_numerator / denom
    valid = valid_mask.to(token_kl.dtype)
    valid_count = valid.sum().clamp_min(1.0)
    active = ((weights != 0) & valid_mask).to(token_kl.dtype)
    kl_sum = (token_kl.detach() * valid).sum()
    js_sum = (token_js.detach() * valid).sum()
    active_count = active.sum()

    return DOPDOutput(
        loss=loss,
        token_kl=token_kl,
        token_js=token_js,
        weights=weights,
        active_fraction=active.sum() / valid_count,
        mean_kl=kl_sum / valid_count,
        mean_js=js_sum / valid_count,
        loss_numerator=loss_numerator,
        normalizer=denom,
        kl_sum=kl_sum,
        js_sum=js_sum,
        active_count=active_count,
        valid_count=valid_count,
    )


def _resolve_weight_method(method: WeightMethod, weight_method: WeightMethod | None) -> WeightMethod:
    if weight_method is not None:
        if weight_method == "vanilla_opd":
            return "all_token"
        if weight_method == "entropy_opd":
            return "entropy"
        if weight_method == "dopd":
            return "js"
        return weight_method
    if method == "vanilla_opd":
        return "all_token"
    if method == "entropy_opd":
        return "entropy"
    if method == "dopd":
        return "js"
    return method


def _apply_js_threshold(
    weights: torch.Tensor,
    token_js: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    if threshold <= 0:
        return weights
    return weights * (token_js >= threshold).to(weights.dtype)


def _apply_topk(
    weights: torch.Tensor,
    valid_mask: torch.Tensor,
    topk_ratio: float,
) -> torch.Tensor:
    if topk_ratio >= 1.0:
        return weights
    if topk_ratio <= 0:
        raise ValueError("topk_ratio must be > 0.")

    selected = torch.zeros_like(valid_mask, dtype=torch.bool)
    batch_size = weights.shape[0]
    for batch_idx in range(batch_size):
        valid_idx = valid_mask[batch_idx].nonzero(as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            continue
        k = max(1, ceil(valid_idx.numel() * topk_ratio))
        values = weights[batch_idx, valid_idx]
        top_idx = torch.topk(values, k=k, largest=True).indices
        selected[batch_idx, valid_idx[top_idx]] = True
    return weights * selected.to(weights.dtype)


def _apply_reward(
    weights: torch.Tensor,
    advantages: torch.Tensor | None,
    reward_mode: RewardMode,
) -> torch.Tensor:
    if reward_mode == "none" or advantages is None:
        return weights

    if advantages.ndim == 1:
        adv = advantages[:, None]
    elif advantages.ndim == 2:
        adv = advantages
    else:
        raise ValueError("advantages must be [batch] or [batch, seq].")

    adv = adv.to(device=weights.device, dtype=weights.dtype)
    if reward_mode == "positive":
        adv = adv.clamp_min(0)
    elif reward_mode != "full":
        raise ValueError(f"Unknown reward_mode: {reward_mode}")
    return weights * adv

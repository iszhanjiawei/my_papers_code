"""Utterance-centered credit and reference-relative flow matching for GRID AuK."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from aligndit.rl.experiment_data import text_advantages
from aligndit.rl_grid_loca.timing import frame_labels


def centered_corrections(labels, local_weight):
    """Compute Eq. 5 per utterance; unknown frames receive zero correction."""
    labels = torch.as_tensor(labels).detach()
    if labels.ndim != 2 or not torch.all((labels == -1) | (labels == 0) | (labels == 1)):
        raise ValueError("Expected frame labels [candidates, frames] in {-1, 0, 1}")
    if not math.isfinite(local_weight) or local_weight < 0:
        raise ValueError("The local credit scale must be finite and nonnegative")
    known = labels >= 0
    unflagged = (labels == 1).float()
    mean = unflagged.sum(dim=1, keepdim=True) / known.sum(dim=1, keepdim=True).clamp_min(1)
    return local_weight * (unflagged - mean) * known


def group_advantages(target_text, candidates, word_spans, target_frames, *, local_weight):
    """Return sentence advantages, per-candidate local increments, and coverage counts."""
    edits = [candidate["edits"] for candidate in candidates]
    sentence = text_advantages([[-e for e in edits]], [edits])[0].float()
    labels = torch.stack([
        frame_labels(target_text, candidate, word_spans, target_frames) for candidate in candidates
    ])
    if labels.shape != (len(candidates), target_frames):
        raise ValueError("Frame labels must cover only the generated target timeline")
    delta = centered_corrections(labels, local_weight)
    active = delta.ne(0).any(dim=1)
    diagnostics = {
        "known_frames": (labels >= 0).sum().item(),
        "error_frames": (labels == 0).sum().item(),
        "ok_frames": (labels == 1).sum().item(),
        "unknown_frames": (labels < 0).sum().item(),
        "local_active_candidates": active.sum().item(),
        "sentence_tied_local_active": int(not sentence.any().item() and active.any().item()),
    }
    return sentence, delta, diagnostics


def threshold_loss(errors, reference_errors, frame_advantage, *, positive_budget=0.1,
                   negative_margin=0.1, relative_fraction=0.5):
    """LoCA Eqs. 6-7. Apply each hinge at the sampled flow time before averaging."""
    if not (math.isfinite(positive_budget) and positive_budget > 0
            and math.isfinite(negative_margin) and negative_margin > 0
            and 0 < relative_fraction <= 1):
        raise ValueError("LoCA requires positive finite budgets and a relative fraction in (0, 1]")
    if errors.shape != reference_errors.shape or errors.ndim != 2:
        raise ValueError("Expected matching per-probe, per-frame policy and reference errors")
    weight = torch.as_tensor(frame_advantage, device=errors.device, dtype=errors.dtype).detach()
    if weight.shape != (errors.shape[1],):
        raise ValueError("Expected one signed coefficient per generated frame")
    anchor = reference_errors.detach()
    lower = anchor - (relative_fraction * anchor).clamp(max=positive_budget)
    upper = anchor + negative_margin
    return (weight.clamp_min(0) * (errors - lower).relu()
            + (-weight).clamp_min(0) * (upper - errors).relu()).mean()


def loss_terms(source, endpoint, condition, reference, *, seed, k, frame_advantage,
               positive_budget=0.1, negative_margin=0.1, relative_fraction=0.5):
    """Return mean FM error, two-sided policy loss, and frozen reference velocity drift."""
    model = source.model
    length = condition.target_frames
    if model.training or reference.training or k < 1 or endpoint.shape[:2] != (1, length):
        raise ValueError("Expected models in eval mode, positive probe count and one target endpoint")
    # AuK is trained noise-to-data. Reproduce its original seeded forward path for both fields.
    generator = torch.Generator(device=source.device).manual_seed(seed)
    endpoint = endpoint.detach().to(device=source.device, dtype=torch.float32)
    times = torch.rand(k, device=source.device, generator=generator)
    noise = torch.randn((k, *endpoint.shape[1:]), device=source.device, generator=generator)
    x = torch.lerp(noise, endpoint, times[:, None, None])
    target_mask = torch.ones((k, length), dtype=torch.bool, device=source.device)
    tokens = condition.tokens.expand(k, -1)
    fixed = model._paired_condition(
        condition.prompt.expand(k, -1, -1), None, target_mask,
        tokens, (tokens != -1).sum(dim=1), condition.video.expand(k, -1, -1), None,
    )
    inputs = dict(
        x=F.pad(x, (0, 0, fixed["prefix_width"], 0)), time=times, **fixed,
        speaker_embedding=condition.speaker.expand(k, -1), cache=False,
    )
    with torch.no_grad():
        frozen = reference.transformer(**inputs)[0].float()
    transformer = model.transformer
    prior = transformer.checkpoint_activations
    transformer.checkpoint_activations = True
    try:
        velocity = transformer(**inputs)[0].float()
    finally:
        transformer.checkpoint_activations = prior
    if velocity.shape != noise.shape or frozen.shape != noise.shape:
        raise ValueError("Expected velocity fields over target frames alone")
    target = endpoint - noise
    errors = (velocity - target).square().mean(dim=-1)
    reference_errors = (frozen - target).square().mean(dim=-1)
    policy = threshold_loss(errors, reference_errors, frame_advantage, positive_budget=positive_budget,
                            negative_margin=negative_margin, relative_fraction=relative_fraction)
    drift = F.mse_loss(velocity, frozen)
    return errors.mean(), policy, drift

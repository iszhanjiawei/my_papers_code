"""Sentence and time-localized group-relative flow matching for GRID."""
from __future__ import annotations

import math

import jiwer
import torch
import torch.nn.functional as F

from aligndit.rl.experiment_data import text_advantages
from aligndit.script.eval.grid_s1_common import normalize_text

FRAME_RATE = 40
SLOTS = 6
MIN_TIME_IOU = 1 / 3
MAX_CENTER_SHIFT_SECONDS = 0.125


def _intersection(gt_span, observed):
    """Return the overlap in target latent frames when both clocks support it."""
    if observed is None:
        return None
    start, end = (float(value) * FRAME_RATE for value in observed)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        return None
    left, right = gt_span
    lo, hi = max(start, left), min(end, right)
    overlap = max(0.0, hi - lo)
    union = max(end, right) - min(start, left)
    center_shift = abs(start + end - left - right) / (2 * FRAME_RATE)
    if overlap / union < MIN_TIME_IOU or center_shift > MAX_CENTER_SHIFT_SECONDS:
        return None
    # Select frames whose center lies inside the shared half-open interval.
    first, stop = math.ceil(lo - 0.5), math.ceil(hi - 0.5)
    return (first, stop) if stop - first >= 2 else None


def group_advantages(target_text, candidates, word_spans, target_frames, *, local_weight):
    """Return sentence [G], frame [G,T] (including local_weight), and counts.

    Each target word uses only candidates with credible generated timestamps.
    A local update requires both a correct and an incorrect word in that set.
    Each active word has the same weight regardless of its duration.
    """
    truth = normalize_text(target_text)
    size = len(candidates)
    if len(truth.split()) != SLOTS or size < 2 or target_frames <= 0:
        raise ValueError("Expected six target words and a group with at least two candidates")
    if not math.isfinite(local_weight) or local_weight < 0:
        raise ValueError("local_weight must be finite and nonnegative")
    if len(word_spans) != SLOTS:
        raise ValueError("Expected six reference word intervals")
    last = 0
    for left, right in word_spans:
        if int(left) != left or int(right) != right or not last <= left < right <= target_frames:
            raise ValueError(f"Invalid reference word intervals: {word_spans}")
        last = right
    edits = [candidate["edits"] for candidate in candidates]
    sentence = text_advantages([[-e for e in edits]], [edits])[0].float()
    frame = torch.zeros(size, target_frames)
    correct = torch.zeros(size, SLOTS, dtype=torch.bool)
    windows = [[] for _ in range(SLOTS)]
    timed = 0
    for i, candidate in enumerate(candidates):
        alignment = jiwer.process_words(truth, candidate["hypothesis"])
        if alignment.substitutions + alignment.deletions + alignment.insertions != edits[i]:
            raise ValueError("Sentence reward and normalized word alignment disagree")
        for chunk in alignment.alignments[0]:
            if chunk.type == "equal":
                correct[i, chunk.ref_start_idx:chunk.ref_end_idx] = True
        if alignment.insertions or alignment.deletions:
            continue
        times = candidate.get("grid_word_times")
        if times is None:
            continue
        if len(times) != SLOTS:
            raise ValueError("Expected six generated timestamps or explicit missing slots")
        for slot, (reference, observed) in enumerate(zip(word_spans, times)):
            if observed is not None:
                timed += 1
            window = _intersection(reference, observed)
            if window is not None:
                windows[slot].append((i, window))

    active_slots = 0
    active_windows = 0
    for slot, entries in enumerate(windows):
        indices = [i for i, _ in entries]
        ok = correct[indices, slot].float()
        if len(entries) < 2 or ok.min() == ok.max():
            continue
        active_slots += 1
        active_windows += len(entries)
        advantage = (ok - ok.mean()) / ok.std(unbiased=False).clamp_min(0.5)
        for a, (i, (left, right)) in zip(advantage.tolist(), entries):
            frame[i, left:right] += a * target_frames / (right - left)
    if active_slots:
        frame.mul_(local_weight / active_slots)
    stats = {
        "mixed_slots": int((correct.any(0) & ~correct.all(0)).sum()),
        "timed_windows": timed,
        "reliable_windows": sum(len(entries) for entries in windows),
        "active_local_slots": active_slots,
        "active_local_windows": active_windows,
    }
    return sentence, frame, stats


def loss_terms(source, endpoint, condition, reference, *, seed, k, frame_advantage):
    """Return ordinary endpoint MSE, signed local endpoint MSE, and frozen drift.

    Without a local contribution, delegate directly to the original AWM loss.
    With local credit reproduce its seeded probes and compute both objectives
    from one differentiable target-frame velocity, excluding all prompt frames.
    """
    length = condition.target_frames
    weights = torch.as_tensor(frame_advantage).detach()
    if weights.shape != (length,) or not torch.isfinite(weights).all():
        raise ValueError("Invalid local advantage over target frames")
    if not weights.any():
        fm, drift = source.loss(endpoint, condition, reference, seed=seed, k=k)
        return fm, fm.new_zeros(()), drift

    model = source.model
    if model.training or reference.training or k < 1 or endpoint.shape[:2] != (1, length):
        raise ValueError("Expected evaluation mode, K positive probes and one target endpoint")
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
        raise ValueError("Expected velocities for target frames only")
    target = endpoint - noise
    fm = F.mse_loss(velocity, target)
    frame_errors = (velocity - target).square().mean(dim=(0, 2))
    local = torch.mean(weights.to(frame_errors) * frame_errors)
    drift = F.mse_loss(velocity, frozen)
    return fm, local, drift

"""Deterministic cross-utterance conditions and grouped rewards for on-policy AWM."""

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch


REWARDS = ("text", "sync", "spk", "emo")
PAIR_SHA256 = "5a0039628dbd64b382bcaf51da7bba791fb6ce642e94c6f67dae7a3a4139ce49"


def seed_for(*parts):
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def read_splits(data_root: Path):
    pair_dir = data_root / "CelebVDub_role_pairs_v1"
    raw = (pair_dir / "pairs.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAIR_SHA256:
        raise ValueError("Training pair manifest differs from the audited cross-reference manifest")
    manifest_path = data_root / "CelebVDub_svae1000k_sample_seed666_fp32/manifests/train.jsonl"
    meta = json.loads((pair_dir / "summary.json").read_text())
    manifest = manifest_path.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != meta["train_manifest_sha256"]:
        raise ValueError("Training manifest and speaker-pair manifest have different provenance")
    records = {}
    for line in manifest.splitlines():
        row = json.loads(line)
        records[row["utterance_key"]] = (row["text"], row["duration_seconds"])
    test_videos = {p.name for p in (data_root / "CelebVDub/video/test").iterdir() if p.is_dir()}
    if not test_videos:
        raise ValueError("Missing official test source-video IDs")
    train, dev = [], []
    for line in raw.splitlines():
        pair = json.loads(line)
        target, reference = pair["target_key"], pair["reference_key"]
        tt = target.split("/")
        rt = reference.split("/")
        if len(tt) != 4 or len(rt) != 4 or tt[:2] != ["celebvdub", "train"] or tt[:3] != rt[:3] or target == reference:
            raise ValueError(f"Invalid cross-utterance training condition {pair}")
        if tt[2] in test_videos:
            continue
        pair["target_text"], pair["seconds"] = records[target]
        pair["reference_text"] = records[reference][0]
        split = dev if seed_for("rl-dev-video-v1", tt[2]) % 20 == 0 else train
        split.append(pair)
    if not train or not dev:
        raise ValueError("Empty training or validation split")
    return train, dev


def stratified_sample(pairs, count, seed):
    """One randomly chosen condition in each equal-count duration stratum."""
    if not 0 < count <= len(pairs):
        raise ValueError("Condition count exceeds available split or is empty")
    ordered = sorted(pairs, key=lambda row: (row["seconds"], row["target_key"]))
    rng = random.Random(seed)
    selected = []
    for index in range(count):
        lo = index * len(ordered) // count
        hi = (index + 1) * len(ordered) // count
        selected.append(ordered[rng.randrange(lo, hi)])
    rng.shuffle(selected)
    return selected


def with_protocol(pair, protocol):
    """Construct the requested version of a target using an audited cross-utterance pair."""
    if protocol == "s2":
        return dict(pair, protocol=protocol)
    if protocol == "s1":
        return dict(pair, protocol=protocol, reference_key=pair["target_key"],
                    reference_text=pair["target_text"], reference_seconds=pair["seconds"], cosine=1.0)
    raise ValueError(f"Unknown dubbing protocol {protocol!r}")


def formal_training_batches(pairs, batch_size, same_conditions, seed):
    """Yield full batches from seeded shuffled passes, independent of the protocol mix."""
    if not 0 <= same_conditions <= batch_size or not 1 <= batch_size <= len(pairs):
        raise ValueError("Invalid condition batch or protocol mix")
    ordered = sorted(pairs, key=lambda p: p["target_key"])
    if len({p["target_key"] for p in ordered}) != len(ordered):
        raise ValueError("Formal training requires one original reference per target")
    batch = []
    epoch = 0
    while True:
        permutation = ordered.copy()
        random.Random(seed_for(seed, "formal-targets", epoch)).shuffle(permutation)
        if batch:
            # At a pass boundary only, move targets already in the partial batch
            # away from its remaining slots. Each pass still visits every target.
            used = {p["target_key"] for p in batch}
            permutation.sort(key=lambda p: p["target_key"] in used)
        for pair in permutation:
            batch.append(pair)
            if len(batch) == batch_size:
                yield [with_protocol(p, "s1" if i < same_conditions else "s2")
                       for i, p in enumerate(batch)]
                batch = []
        epoch += 1


def formal_dev_pairs(pairs, count, seed):
    """Pair both protocols on a fixed, length-stratified and source-diverse dev sample."""
    if not 0 < count <= len(pairs):
        raise ValueError("Formal dev target count exceeds available conditions")
    strata = defaultdict(list)
    for pair in sorted(pairs, key=lambda p: p["target_key"]):
        seconds = pair["seconds"]
        words = len(pair["target_text"].split())
        strata[(seconds >= 2, seconds >= 4, seconds >= 8, words > 5, words > 12)].append(pair)
    rng = random.Random(seed_for(seed, "formal-paired-dev"))
    # Largest-remainder allocation preserves the distribution across joint
    # duration and transcript-length strata, including the under-two-second tail.
    quotas = {s: len(rows) * count // len(pairs) for s, rows in strata.items()}
    remainders = sorted(strata, key=lambda s: (-(len(strata[s])*count % len(pairs)), s))
    for s in remainders[:count - sum(quotas.values())]:
        quotas[s] += 1
    slots = [s for s in sorted(quotas) for _ in range(quotas[s])]
    rng.shuffle(slots)
    for rows in strata.values():
        rng.shuffle(rows)
    source_counts = Counter()
    selected = []
    for s in slots:
        rows = strata[s]
        index = min(range(len(rows)), key=lambda i: source_counts[rows[i]["target_key"].split("/")[2]])
        pair = rows.pop(index)
        source_counts[pair["target_key"].split("/")[2]] += 1
        selected.extend(with_protocol(pair, protocol) for protocol in ("s1", "s2"))
    return selected


def relative_advantages(scores, weights, floor=1e-6, normalization="batch"):
    """Compute signed advantages from one complete [condition, candidate, objective] batch.

    'batch' scales objectives by their batch std; 'raw' uses the weighted raw
    scores. Both standardize the fused score within each condition. 'group'
    standardizes each objective within each condition and globally standardizes
    the weighted sum across all candidates. Variances use population moments.
    """
    x = torch.as_tensor(scores, dtype=torch.float64).detach().cpu()
    w = torch.as_tensor(weights, dtype=x.dtype).detach().cpu()
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 2 or x.shape[2] != len(REWARDS):
        raise ValueError("Expected at least one complete group with two or more candidates")
    if w.shape != (len(REWARDS),) or not torch.isfinite(w).all() or (w < 0).any() or not w.any():
        raise ValueError("Expected finite, non-negative objective weights with positive sum")
    if not torch.isfinite(x).all() or not math.isfinite(floor) or floor <= 0:
        raise ValueError("Non-finite reward or invalid standard-deviation floor")
    std = x.std(dim=(0, 1), unbiased=False)
    if normalization == "batch":
        scaled = x / std.clamp_min(floor) * (std > floor) * w
    elif normalization == "raw":
        scaled = x * w
    elif normalization == "group":
        objective_std = x.std(dim=1, keepdim=True, unbiased=False)
        scaled = (x - x.mean(dim=1, keepdim=True)) / objective_std.clamp_min(floor)
        scaled = scaled * (objective_std > floor) * w
    else:
        raise ValueError(f"Unknown reward normalization: {normalization!r}")
    fused = scaled.sum(dim=-1)
    group_std = fused.std(dim=1, unbiased=False, keepdim=True)
    active = group_std[:, 0] > floor
    if normalization == "group":
        # An exactly cancelled/tied group carries no preference, even if the
        # batch mean includes tiny round-off from another group's z-scores.
        valid_fused = torch.where(active[:, None], fused, 0.0)
        denominator = valid_fused.std(unbiased=False)
        active = active & (denominator > floor)
        centered = valid_fused - valid_fused.mean()
    else:
        denominator = group_std
        centered = fused - fused.mean(dim=1, keepdim=True)
    advantages = torch.where(active[:, None], centered / denominator.clamp_min(floor), 0.0)
    ii, jj = torch.triu_indices(x.shape[1], x.shape[1], offset=1)
    total_diff = fused[:, ii] - fused[:, jj]
    logs = {"active_groups": int(active.sum()), "text_tied_fraction": float((x[:, :, 0].amax(1) == x[:, :, 0].amin(1)).double().mean())}
    sync_diff = x[:, ii, REWARDS.index("sync")] - x[:, jj, REWARDS.index("sync")]
    spk_diff = x[:, ii, REWARDS.index("spk")] - x[:, jj, REWARDS.index("spk")]
    comparable = (sync_diff != 0) & (spk_diff != 0)
    conflicts = comparable & (sync_diff.sign() != spk_diff.sign())
    logs["sync_spk/comparable_pairs"] = int(comparable.sum())
    logs["sync_spk/rank_conflict_fraction"] = int(conflicts.sum()) / max(1, logs["sync_spk/comparable_pairs"])
    for j, name in enumerate(REWARDS):
        group_var = x[:, :, j].var(dim=1, unbiased=False).mean()
        diff_without = total_diff - (scaled[:, ii, j] - scaled[:, jj, j])
        logs[f"{name}/mean"] = x[:, :, j].mean().item()
        logs[f"{name}/std"] = std[j].item()
        logs[f"{name}/within_fraction"] = (group_var / std[j].square().clamp_min(floor**2)).item()
        logs[f"{name}/rank_flip_fraction"] = ((total_diff * diff_without) < 0).double().mean().item()
    return advantages, fused, logs

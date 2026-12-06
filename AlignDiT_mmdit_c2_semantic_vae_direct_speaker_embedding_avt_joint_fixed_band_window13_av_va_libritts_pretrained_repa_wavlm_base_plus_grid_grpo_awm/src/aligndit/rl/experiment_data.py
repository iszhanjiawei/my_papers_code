"""Deterministic cross-utterance conditions and grouped rewards for on-policy AWM."""

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch


REWARDS = ("text", "sync", "spk", "emo")
GRID_CACHE_NAME = "GRID_svae1000k_sample_seed666_fp32"
MANIFEST_SHA256 = {
    "train": "46532a02d9d9ef03127aa358bab4788640575f19b3d11efc850086ef107298e7",
    "val": "c86309f5c5a0b9910608e74f54f82e71f0c30340b06b7c73dad6cb2a2b4a6230",
}
PAIR_SHA256 = "e0f277357887b71c8653f761e9ef492140d3ad0378fb63804cf4c9bc0ae89f5f"


def seed_for(*parts):
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)



def _grid_rows(cache, split):
    """Read the pinned parent manifests, retaining only the fields used for pairing."""
    path = cache / "manifests" / (split + ".jsonl")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256[split]:
        raise ValueError(f"GRID {split} manifest differs from the 100k parent")
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["utterance_key"]
        if row["split"] != split or row["audio_relative_path"] != f"{split}/{key.removeprefix('grid/')}.wav":
            raise ValueError(f"Wrong GRID split or audio path for {key}")
        corpus, speaker, clip = key.split("/")
        if corpus != "grid" or speaker != row["speaker"] or key in rows:
            raise ValueError(f"Invalid or duplicate GRID identity {key}")
        rows[key] = {"target_key": key, "target_text": row["text"], "speaker": speaker,
                     "seconds": row["duration_seconds"]}
    return rows


def _speaker_partitions(rows):
    """Withdraw approximately 5% of each speaker's train utterances before pairing."""
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["speaker"]].append(row)
    train, dev = [], []
    for speaker, group in sorted(groups.items()):
        group.sort(key=lambda r: (seed_for("grid-rl-dev-v1", r["target_key"]), r["target_key"]))
        count = max(2, round(len(group) / 20))
        for destination, subset in ((dev, group[:count]), (train, group[count:])):
            # GRID commands are unique within speaker in the audited split. A
            # shuffled cycle is therefore a different-text, one-to-one matching.
            ordered = sorted(subset, key=lambda r: (seed_for("grid-rl-reference-v1", r["target_key"]), r["target_key"]))
            if len(ordered) < 2 or len({r["target_text"] for r in ordered}) != len(ordered):
                raise ValueError(f"GRID split lacks distinct same-speaker reference commands for {speaker}")
            for index, target in enumerate(ordered):
                reference = ordered[(index + 1) % len(ordered)]
                destination.append(dict(target, reference_key=reference["target_key"],
                                        reference_text=reference["target_text"], reference_seconds=reference["seconds"]))
    return train, dev


def _pair_manifest_hash(train, dev):
    digest = hashlib.sha256()
    for split, rows in (("train", train), ("dev", dev)):
        for row in sorted(rows, key=lambda item: item["target_key"]):
            digest.update((json.dumps([split, row], sort_keys=True, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def read_splits(data_root: Path):
    """Create RL train/dev pairs from GRID train only and verify official val isolation."""
    cache = Path(data_root) / GRID_CACHE_NAME
    complete = json.loads((cache / "complete.json").read_text())
    if ((cache / "WRITE_ACTIVE.json").exists() or complete.get("dataset") != "GRID"
            or complete.get("complete") is not True or complete.get("missing") != [] or complete.get("invalid") != []
            or complete.get("split_counts") != {"train": 29531, "val": 3274}):
        raise ValueError("Expected the completed GRID training cache used by the 100k parent")
    rows = _grid_rows(cache, "train")
    held_out = _grid_rows(cache, "val")
    if rows.keys() & held_out.keys():
        raise ValueError("Official GRID validation utterance present in training data")
    train, dev = _speaker_partitions(rows)
    if _pair_manifest_hash(train, dev) != PAIR_SHA256:
        raise ValueError("GRID train/dev reference assignments changed")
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
                    reference_text=pair["target_text"], reference_seconds=pair["seconds"])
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
    """Sample proportional speaker strata, then evaluate each target under both protocols."""
    if not 0 < count <= len(pairs):
        raise ValueError("Formal dev target count exceeds available conditions")
    groups = defaultdict(list)
    for pair in sorted(pairs, key=lambda item: item["target_key"]):
        groups[pair["speaker"]].append(pair)
    quotas = {speaker: len(rows) * count // len(pairs) for speaker, rows in groups.items()}
    remainder = sorted(groups, key=lambda s: (-(len(groups[s]) * count % len(pairs)), s))
    for speaker in remainder[:count - sum(quotas.values())]:
        quotas[speaker] += 1
    rng = random.Random(seed_for(seed, "formal-paired-dev"))
    targets = []
    for speaker, quota in sorted(quotas.items()):
        targets.extend(rng.sample(groups[speaker], quota))
    rng.shuffle(targets)
    return [with_protocol(pair, protocol) for pair in targets for protocol in ("s1", "s2")]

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

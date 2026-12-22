"""VoxDub speaker-screened conditioning pairs and group-relative AWM rewards."""

import hashlib
import json
import math
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch


REWARDS = ("text", "sync", "spk", "emo")
VAL_SHA256 = "40d166419c76c600a3c634b6d1777a59a1de52656ae4d435088784dd88e67c45"
SEED = 666
MIN_SECONDS, MAX_SECONDS = 2.0, 10.0
MIN_COSINE, MAX_TEXT_MATCH = 0.65, 0.8


def seed_for(*parts):
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def _words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    return tuple(re.findall(r"[^\W_]+", text))


def overlapping_text(a, b):
    if not a or not b:
        return True
    if len(a) > len(b):
        a, b = b, a
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    longest = matcher.find_longest_match().size
    return (
        longest == len(a) or (longest >= 3 and longest >= MAX_TEXT_MATCH * len(a)) or matcher.ratio() >= MAX_TEXT_MATCH
    )


def reference_priority(target_key, ref_key):
    return hashlib.sha256(f"{SEED}\0{target_key}\0{ref_key}".encode()).digest()


def _seconds(record):
    return record["num_samples"] / 16000


def _disjoint(a, b):
    return a["end"] <= b["start"] or b["end"] <= a["start"]


def _pair_video(rows, embeddings):
    """Follow the original CAM++/transcript screening, with VoxDub source timestamps."""
    keys = [r["utterance_key"] for r in rows]
    seconds = [_seconds(r) for r in rows]
    words = [_words(r["text"]) for r in rows]
    matrix = np.stack(embeddings).astype(np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    cosines = (matrix @ matrix.T).clip(-1.0, 1.0)
    for i, key in enumerate(keys):
        candidates = [
            j
            for j, other in enumerate(rows)
            if j != i
            and MIN_SECONDS <= seconds[j] <= MAX_SECONDS
            and cosines[i, j] >= MIN_COSINE
            and _disjoint(rows[i], other)
        ]
        for j in sorted(candidates, key=lambda j: reference_priority(key, keys[j])):
            if np.array_equal(matrix[i], matrix[j]) or overlapping_text(words[i], words[j]):
                continue
            yield {"target_key": key, "reference_key": keys[j], "cosine": round(float(cosines[i, j]), 12)}
            break


def _read_manifests(ds):
    root = Path(ds.cache_root) / "manifests"
    hashes = {"train": ds.expected_manifest_sha256, "val": VAL_SHA256}
    records = {}
    sources = {}
    for split, expected in hashes.items():
        path = root / f"{split}.jsonl"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Changed VoxDub manifest: {path}")
        lines = raw.splitlines()
        if len(lines) != ds.voxdub_split_counts[split]:
            raise ValueError(f"Invalid VoxDub record count: {path}")
        for row in map(json.loads, lines):
            key, video = row["utterance_key"], row["video_id"]
            if (
                row["split"] != split
                or key != f"{split}/{video}/{row['segment_id']}"
                or key in records
                or sources.setdefault(video, split) != split
                or not row["start"] < row["end"]
            ):
                raise ValueError(f"Invalid duplicate or cross-split VoxDub record: {key}")
            records[key] = row
    return records, hashes


def _build_pairs(directory, records, camp, provenance):
    from aligndit.model.speaker_embedding import validate_speaker_embedding_array

    groups = defaultdict(list)
    for key in sorted(records):
        row = records[key]
        groups[row["video_id"]].append(row)

    def load_embedding(row):
        path = camp / (row["utterance_key"] + ".npy")
        vector = np.load(path, allow_pickle=False)
        validate_speaker_embedding_array(vector, source=path)
        return vector

    pairs = []
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, rows in enumerate(groups.values(), 1):
            vectors = list(pool.map(load_embedding, rows))
            for row, vector in zip(rows, vectors):
                digest.update(row["utterance_key"].encode() + b"\0" + vector.astype("<f4", copy=False).tobytes())
            pairs.extend(_pair_video(rows, vectors))
            if i % 250 == 0:
                print(f"VoxDub CAM++ screening: {i}/{len(groups)} videos, {len(pairs)} pairs", flush=True)
    counts = Counter(records[p["target_key"]]["split"] for p in pairs)
    if not counts["train"] or not counts["val"]:
        raise ValueError("No valid VoxDub pairs in a required split")
    raw = "".join(
        json.dumps(p, sort_keys=True, allow_nan=False) + "\n" for p in sorted(pairs, key=lambda p: p["target_key"])
    ).encode()
    summary = {
        "provenance": provenance,
        "pairs_sha256": hashlib.sha256(raw).hexdigest(),
        "train_val_vectors_sha256": digest.hexdigest(),
        "accepted": counts,
        "excluded": len(records) - len(pairs),
        "source_videos": len(groups),
        "selection": "min SHA256(seed NUL target NUL reference), same video, disjoint time, distinct text and CAM++",
        "speaker_identity": "CAM++ screening only, no verified speaker labels",
    }
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        for name, data in (("pairs.jsonl", raw), ("summary.json", (json.dumps(summary, indent=2) + "\n").encode())):
            tmp = Path(temp) / name
            tmp.write_bytes(data)
            tmp.replace(directory / name)


def read_splits(config, cache_root: Path):
    """Build train/val pairs once, then verify the cached pair manifest before reuse."""
    from aligndit.model.speaker_embedding import validate_speaker_cache_metadata

    ds = config.datasets
    camp = Path(ds.speaker_embedding_cache_dir)
    meta = validate_speaker_cache_metadata(
        camp, model_id=ds.speaker_embedding_model_id, checkpoint_sha256=ds.speaker_embedding_checkpoint_sha256
    )
    if meta["manifest_sha256"] != ds.expected_inventory_sha256:
        raise ValueError("VoxDub CAM++ cache belongs to a different inventory")
    records, hashes = _read_manifests(ds)
    provenance = {
        "manifests": hashes,
        "camp_checkpoint": meta["checkpoint_sha256"],
        "seed": SEED,
        "min_cosine": MIN_COSINE,
        "max_text_match": MAX_TEXT_MATCH,
        "reference_seconds": [MIN_SECONDS, MAX_SECONDS],
    }
    directory = cache_root / "voxdub_pairs_v1"
    if not (directory / "summary.json").exists():
        _build_pairs(directory, records, camp, provenance)
    summary = json.loads((directory / "summary.json").read_text())
    raw = (directory / "pairs.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if summary["provenance"] != provenance or digest != summary["pairs_sha256"]:
        raise ValueError(f"Incompatible or corrupted VoxDub pair cache: {directory}")
    splits = {"train": [], "val": []}
    seen = set()
    for pair in map(json.loads, raw.splitlines()):
        key = pair["target_key"]
        target, ref = records[key], records[pair["reference_key"]]
        if (
            key in seen
            or target["video_id"] != ref["video_id"]
            or target["split"] != ref["split"]
            or not _disjoint(target, ref)
            or not MIN_SECONDS <= _seconds(ref) <= MAX_SECONDS
            or not MIN_COSINE <= pair["cosine"] <= 1.0
        ):
            raise ValueError(f"Invalid VoxDub pair: {pair}")
        seen.add(key)
        pair.update(
            target_text=target["text"],
            reference_text=ref["text"],
            seconds=_seconds(target),
            reference_seconds=_seconds(ref),
        )
        splits[target["split"]].append(pair)
    for split, pairs in splits.items():
        if not pairs or len(pairs) != summary["accepted"][split]:
            raise ValueError(f"Inconsistent VoxDub {split} pair count")
    return splits["train"], splits["val"], records, digest


def with_protocol(pair, protocol):
    """Construct the requested version of a target using an audited cross-utterance pair."""
    if protocol == "s2":
        return dict(pair, protocol=protocol)
    if protocol == "s1":
        return dict(
            pair,
            protocol=protocol,
            reference_key=pair["target_key"],
            reference_text=pair["target_text"],
            reference_seconds=pair["seconds"],
            cosine=1.0,
        )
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
                yield [with_protocol(p, "s1" if i < same_conditions else "s2") for i, p in enumerate(batch)]
                batch = []
        epoch += 1


def formal_dev_pairs(pairs, count, seed, protocols=("s1", "s2")):
    """Select a fixed, length-stratified and source-diverse dev sample."""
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
    remainders = sorted(strata, key=lambda s: (-(len(strata[s]) * count % len(pairs)), s))
    for s in remainders[: count - sum(quotas.values())]:
        quotas[s] += 1
    slots = [s for s in sorted(quotas) for _ in range(quotas[s])]
    rng.shuffle(slots)
    for rows in strata.values():
        rng.shuffle(rows)
    source_counts = Counter()
    selected = []
    for s in slots:
        rows = strata[s]
        index = min(range(len(rows)), key=lambda i: source_counts[rows[i]["target_key"].split("/")[1]])
        pair = rows.pop(index)
        source_counts[pair["target_key"].split("/")[1]] += 1
        selected.extend(with_protocol(pair, protocol) for protocol in protocols)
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
    logs = {
        "active_groups": int(active.sum()),
        "text_tied_fraction": float((x[:, :, 0].amax(1) == x[:, :, 0].amin(1)).double().mean()),
    }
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

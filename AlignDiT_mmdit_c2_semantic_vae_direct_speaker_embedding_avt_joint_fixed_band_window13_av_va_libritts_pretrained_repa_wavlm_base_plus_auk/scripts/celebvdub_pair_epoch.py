"""Write exhaustive cross-utterance pairs and a baseline-duration training epoch."""

import argparse
from bisect import bisect_left
from collections import Counter
import hashlib
import json
import math
from operator import index
import os
from pathlib import Path
import random
import tempfile


def _write_jsonl(path, records):
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        for record in records:
            line = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
    return digest.hexdigest()


def _columns(rows):
    keys = [r["utterance_key"] for r in rows]
    if len(set(keys)) != len(keys) or any(not k.startswith("celebvdub/train/") for k in keys):
        raise ValueError("Expected unique CelebV-Dub training keys")
    seconds = [float(r["duration_seconds"]) for r in rows]
    if not seconds or any(not math.isfinite(s) or s <= 0 for s in seconds):
        raise ValueError("Expected nonempty training rows with positive finite durations")
    return keys, seconds


def _pair_record(keys, seconds, i, edge):
    j, cam, wavlm, tier, face = edge
    record = dict(target_key=keys[i], reference_key=keys[j], target_seconds=seconds[i],
                  reference_seconds=seconds[j], cam_cosine=cam, wavlm_cosine=wavlm, tier=tier)
    if face is not None:
        record["face_cosine"] = face
    return record


def _select_epoch(targets, refs, seconds, seed, epoch_number):
    if epoch_number < 0:
        raise ValueError("The epoch must be a nonnegative integer")
    rng = random.Random(seed)
    for i in targets:
        # Prefer references within the original 2–10 s range. Higher joint
        # scores rank first, with reproducible rotation among nearby scores.
        def rank(edge):
            j, cam, wavlm = edge[:3]
            return (not 2 <= seconds[j] <= 10, -math.floor(min(cam, wavlm) * 20),
                    rng.getrandbits(64))
        refs[i].sort(key=rank)
        if epoch_number:
            offset = epoch_number % len(refs[i])
            refs[i] = refs[i][offset:] + refs[i][:offset]
    if epoch_number:
        rng.seed(f"{seed}:{epoch_number}")
    epoch = [(i, 0) for i in targets]
    slots = [duration for i, duration in enumerate(seconds) if not refs[i]]
    # Interleave long and short slots so a duration deficit or surplus from a
    # scarce bin can be absorbed by the next slot from a more plentiful bin.
    rng.shuffle(slots)
    unfilled = 0
    residual = 0.0
    depth = 1
    while unfilled < len(slots):
        candidates = sorted((seconds[i], rng.random(), i) for i in targets if len(refs[i]) > depth)
        if not candidates:
            break
        # Use at most one extra direction per eligible target in each round.
        while candidates and unfilled < len(slots):
            requested = slots[unfilled] + residual
            right = bisect_left(candidates, (requested,))
            left = max(0, right - 1)
            if right == len(candidates) or requested - candidates[left][0] < candidates[right][0] - requested:
                chosen = left
            else:
                chosen = right
            duration, _, i = candidates.pop(chosen)
            epoch.append((i, depth))
            residual = requested - duration
            unfilled += 1
        depth += 1
    rng.shuffle(epoch)
    return epoch


def write_pair_bundle(out_dir, rows, edges, seed=666):
    """Publish a fresh directory atomically. Indices in edges refer to the input row order.

    Each edge is (i, j, CAM++ cosine, WavLM cosine, tier[, face cosine]). The caller supplies
    verified distinct-utterance pairs, once per unordered pair. Both endpoints
    are eligible targets. The full pool is independent of the epoch seed.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out_dir}")
    keys, seconds = _columns(rows)
    refs = [[] for _ in rows]
    for edge in edges:
        if len(edge) == 5:
            i, j, cam, wavlm, tier = edge
            face = None
        else:
            i, j, cam, wavlm, tier, face = edge
            if face is not None:
                face = float(face)
                if not abs(face) <= 1.00001:
                    raise ValueError(f"Invalid face cosine for {i}, {j}")
        i, j, cam, wavlm = index(i), index(j), float(cam), float(wavlm)
        if not (0 <= i < len(rows) and 0 <= j < len(rows)) or i == j:
            raise ValueError(f"Invalid pair endpoints {i}, {j}")
        if not (abs(cam) <= 1.00001 and abs(wavlm) <= 1.00001):
            raise ValueError(f"Invalid cosine for {keys[i]}, {keys[j]}")
        if not isinstance(tier, str) or not tier:
            raise ValueError("Every edge requires a nonempty tier")
        refs[i].append((j, cam, wavlm, tier, face))
        refs[j].append((i, cam, wavlm, tier, face))
    targets = [i for i, choices in enumerate(refs) if choices]
    if not targets:
        raise ValueError("No eligible reference-target pairs")

    pool_tiers = Counter()
    for choices in refs:
        choices.sort(key=lambda edge: edge[0])
        previous = None
        for j, _, _, tier, _ in choices:
            if j == previous:
                raise ValueError(f"Duplicate input edge involving {keys[j]}")
            previous = j
            pool_tiers[tier] += 1
    paired_count = sum(len(choices) for choices in refs)
    paired_seconds = math.fsum(seconds[i] * len(refs[i]) for i in targets)
    eligible_seconds = math.fsum(seconds[i] for i in targets)
    baseline_seconds = math.fsum(seconds)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}.", dir=out_dir.parent) as tmp:
        # Keep a child to rename so TemporaryDirectory still cleans up its own path.
        directory = Path(tmp) / "bundle"
        directory.mkdir()
        pool_digest = _write_jsonl(directory / "pairs.jsonl",
                                   (_pair_record(keys, seconds, i, edge) for i in targets for edge in refs[i]))
        epoch = _select_epoch(targets, refs, seconds, seed, 0)
        epoch_digest = _write_jsonl(directory / "epoch.jsonl",
                                    (_pair_record(keys, seconds, i, refs[i][d]) for i, d in epoch))
        exposure = Counter(i for i, _ in epoch)
        epoch_tiers = Counter(refs[i][d][3] for i, d in epoch)
        epoch_seconds = math.fsum(seconds[i] for i, _ in epoch)
        summary = {
            "seed": seed,
            "baseline": {"unique_targets": len(rows), "target_hours": baseline_seconds / 3600},
            "eligible": {"unique_targets": len(targets), "unique_target_hours": eligible_seconds / 3600,
                         "unpaired_targets": len(rows) - len(targets),
                         "unpaired_target_hours": (baseline_seconds - eligible_seconds) / 3600},
            "pool": {"directed_pairs": paired_count, "unordered_pairs": paired_count // 2,
                     "target_exposure_hours": paired_seconds / 3600,
                     "directed_pairs_by_tier": dict(sorted(pool_tiers.items())), "sha256": pool_digest},
            "epoch": {"directed_pairs": len(epoch), "unique_targets": len(exposure),
                      "unique_target_hours": eligible_seconds / 3600,
                      "target_exposure_hours": epoch_seconds / 3600,
                      "target_exposure_fraction_of_baseline": epoch_seconds / baseline_seconds,
                      "pair_count_minus_baseline": len(epoch) - len(rows),
                      "exposure_seconds_minus_baseline": epoch_seconds - baseline_seconds,
                      "directed_pairs_by_tier": dict(sorted(epoch_tiers.items())),
                      "targets_by_exposures": dict(sorted(Counter(exposure.values()).items())),
                      "sha256": epoch_digest},
        }
        with (directory / "summary.json").open("w") as file:
            json.dump(summary, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
        directory.rename(out_dir)
    return summary


def write_rotated_epoch(pool, manifest, epoch_number, output, seed=666):
    """Recreate one epoch from published scores; the primary reference cycles through all choices."""
    pool, manifest, output = Path(pool), Path(manifest), Path(output)
    with manifest.open() as file:
        keys, seconds = _columns([json.loads(line) for line in file])
    by_key = {key: i for i, key in enumerate(keys)}
    refs = [[] for _ in keys]
    pool_hash = hashlib.sha256()
    previous = (-1, -1)
    with pool.open("rb") as source:
        for line in source:
            pool_hash.update(line)
            row = json.loads(line)
            i, j = by_key[row["target_key"]], by_key[row["reference_key"]]
            if (i, j) <= previous or i == j:
                raise ValueError("Expected distinct pairs in the published canonical order")
            if row["target_seconds"] != seconds[i] or row["reference_seconds"] != seconds[j]:
                raise ValueError("Pair durations differ from the training manifest")
            refs[i].append((j, row["cam_cosine"], row["wavlm_cosine"], row["tier"], row.get("face_cosine")))
            previous = (i, j)
    summary_path = pool.with_name("summary.json")
    if summary_path.exists():
        with summary_path.open() as source:
            summary = json.load(source)
        if pool_hash.hexdigest() != summary["pool"]["sha256"]:
            raise ValueError("The pool checksum differs from its published summary")
    targets = [i for i, choices in enumerate(refs) if choices]
    if not targets:
        raise ValueError("The published pool has no eligible targets")
    epoch = _select_epoch(targets, refs, seconds, seed, epoch_number)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".celeb-epoch.", dir=output.parent) as tmp:
        staged = Path(tmp) / "epoch.jsonl"
        digest = _write_jsonl(staged, (_pair_record(keys, seconds, i, refs[i][d]) for i, d in epoch))
        # A hard link publishes the completed file without replacing another writer's output.
        os.link(staged, output)
    return {
        "epoch": epoch_number, "seed": seed, "path": str(output), "sha256": digest,
        "pairs": len(epoch), "unique_targets": len(targets),
        "target_exposure_hours": math.fsum(seconds[i] for i, _ in epoch) / 3600,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rotate reference clips for a baseline-duration epoch.")
    parser.add_argument("--pool", type=Path, required=True, help="Published pairs.jsonl")
    parser.add_argument("--manifest", type=Path, required=True, help="Canonical CelebV-Dub train.jsonl")
    parser.add_argument("--epoch", type=int, required=True, help="Zero-based epoch number")
    parser.add_argument("--output", type=Path, required=True, help="New epoch JSONL path")
    parser.add_argument("--seed", type=int, default=666)
    args = parser.parse_args()
    result = write_rotated_epoch(args.pool, args.manifest, args.epoch, args.output, args.seed)
    print(json.dumps(result, indent=2))

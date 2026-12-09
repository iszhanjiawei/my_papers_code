"""Prepare and rotate speaker-similarity-prioritized CelebV-Dub training pairs."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import shutil
import tempfile

import numpy as np

from celebvdub_pair_epoch import _columns, _pair_record, _write_jsonl
from celebvdub_quality_sampling import DUAL_THRESHOLD as THRESHOLD, MAX_SCORE_GAP as NEAR_BEST, select_quality_epoch
from prepare_celebvdub_auk_pairs import MANIFEST, MANIFEST_SHA


def read_manifest(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the canonical CelebV-Dub train manifest in source order")
    return _columns(list(map(json.loads, content.splitlines())))


def read_pairs(path, expected_hash, keys, seconds):
    indices = {key: i for i, key in enumerate(keys)}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            r = json.loads(line)
            i, j = indices[r["target_key"]], indices[r["reference_key"]]
            if i == j or r["target_seconds"] != seconds[i] or r["reference_seconds"] != seconds[j]:
                raise ValueError(f"Invalid pair or durations in {path}: {keys[i]}, {keys[j]}")
            yield i, (j, r["cam_cosine"], r["wavlm_cosine"], r["tier"], r.get("face_cosine"))
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Pair manifest checksum mismatch: {path}")


def joint(edge):
    return min(edge[1], edge[2])


def quality_pool(keys, seconds, sources):
    # The union of directed nominations retains AuK's two directions per pair.
    # A fallback need only be nominated by the endpoint which relies on it.
    kept = {}
    fallback = [[] for _ in keys]
    for path, checksum in sources:
        for i, edge in read_pairs(path, checksum, keys, seconds):
            j = edge[0]
            if joint(edge) >= THRESHOLD:
                if i < j:
                    if (i, j) in kept:
                        raise ValueError(f"Repeated strong pair: {keys[i]}, {keys[j]}")
                    kept[i, j] = edge[1:]
            else:
                fallback[i].append(edge)
    supported = {i for pair in kept for i in pair}
    for i, choices in enumerate(fallback):
        if i in supported or not choices:
            continue
        best = max(map(joint, choices))
        near = [edge for edge in choices if joint(edge) >= best - NEAR_BEST]
        for j, cam, wavlm, tier, face in near:
            kept[min(i, j), max(i, j)] = (cam, wavlm, tier, face)
    refs = [[] for _ in keys]
    for (i, j), scores in kept.items():
        refs[i].append((j, *scores))
        refs[j].append((i, *scores))
    for choices in refs:
        choices.sort(key=lambda edge: edge[0])
    return refs


def measure(selected, seconds):
    counts = Counter()
    tiers = Counter()
    scores = []
    passing_targets = set()
    passing_samples = 0
    # The canonical source encodes durations as integer counts of 16 kHz samples.
    for i, edge in selected:
        counts[i] += 1
        tiers[edge[3]] += 1
        scores.append(edge[1:3])
        if joint(edge) >= THRESHOLD:
            passing_targets.add(i)
            passing_samples += round(seconds[i] * 16000)
    a = np.asarray(scores)
    passed = np.min(a, axis=1) >= THRESHOLD
    return {
        "directed_pairs": len(scores), "unique_targets": len(counts),
        "unique_target_hours": math.fsum(seconds[i] for i in counts) / 3600,
        "target_exposure_hours": math.fsum(seconds[i] * n for i, n in counts.items()) / 3600,
        "dual_070_rows": int(passed.sum()), "dual_070_fraction": float(passed.mean()),
        "dual_070_exposure_hours": passing_samples / (16000 * 3600),
        "dual_070_unique_targets": len(passing_targets),
        "dual_070_unique_target_hours": math.fsum(seconds[i] for i in passing_targets) / 3600,
        "median_cam": float(np.median(a[:, 0])), "median_wavlm": float(np.median(a[:, 1])),
        "p05_cam": float(np.quantile(a[:, 0], .05)), "p05_wavlm": float(np.quantile(a[:, 1], .05)),
        "both_below_040": int((a.max(axis=1) < .4).sum()),
        "targets_by_exposures": dict(sorted(Counter(counts.values()).items())),
        "directed_pairs_by_tier": dict(sorted(tiers.items())),
    }


def records(keys, seconds, selected):
    return (_pair_record(keys, seconds, i, edge) for i, edge in selected)


def strict_rotation(refs, seconds, seed, epoch):
    strong = [[edge for edge in choices if joint(edge) >= THRESHOLD] for choices in refs]
    targets = [i for i, choices in enumerate(strong) if choices]
    if not targets:
        raise ValueError("No jointly passing references")
    # Match original target exposure hours, preserving approximately the mean
    # target duration of the strict subset rather than over-repeating short clips.
    row_count = round(len(targets) * math.fsum(seconds) / math.fsum(seconds[i] for i in targets))
    return select_quality_epoch(targets, strong, seconds, seed, epoch, row_count=row_count)


def build(args):
    keys, seconds = read_manifest(args.manifest)
    previous = json.loads((args.source / "summary.json").read_text())
    added = json.loads((args.additional / "summary.json").read_text())
    if (added["source_manifest_sha256"] != MANIFEST_SHA or
            added["source_pool_sha256"] != previous["pool"]["sha256"]):
        raise ValueError("The supplemental retrieval used a different inventory")
    refs = quality_pool(keys, seconds, [
        (args.source / "pairs.jsonl", previous["pool"]["sha256"]),
        (args.additional / "additional_pairs.jsonl", added["directed_pairs_sha256"]),
    ])
    targets = [i for i, choices in enumerate(refs) if choices]
    epoch = select_quality_epoch(targets, refs, seconds, args.seed, 0)
    # One distinct target per row in this optional view; no duration-matched repeats.
    strict_epoch = {}
    for i, edge in epoch:
        if joint(edge) >= THRESHOLD and (i not in strict_epoch or joint(edge) > joint(strict_epoch[i])):
            strict_epoch[i] = edge
    pool = [(i, edge) for i in targets for edge in refs[i]]
    summary = {"source_manifest_sha256": MANIFEST_SHA, "source_pool_sha256": previous["pool"]["sha256"],
               "retrieval": added, "seed": args.seed, "dual_threshold": THRESHOLD, "near_best_gap": NEAR_BEST}
    paths = (("pool", "pairs.jsonl", pool), ("epoch", "epoch.jsonl", epoch),
             ("strict", "strict_once.jsonl", list(strict_epoch.items())),
             ("strict_epoch", "strict_epoch.jsonl", strict_rotation(refs, seconds, args.seed, 0)))
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "bundle"
        staging.mkdir()
        for label, filename, selection in paths:
            stats = measure(selection, seconds)
            stats["sha256"] = _write_jsonl(staging / filename, records(keys, seconds, selection))
            summary[label] = stats
        shutil.copyfile(args.additional / "additional_pairs.jsonl", staging / "additional_pairs.jsonl")
        with (staging / "summary.json").open("w") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        staging.rename(output)
    print(json.dumps(summary["epoch"], indent=2))


def rotate(args):
    keys, seconds = read_manifest(args.manifest)
    report = json.loads((args.bundle / "summary.json").read_text())
    if report["source_manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Source manifest mismatch")
    refs = [[] for _ in keys]
    for i, edge in read_pairs(args.bundle / "pairs.jsonl", report["pool"]["sha256"], keys, seconds):
        refs[i].append(edge)
    seed = args.seed if args.seed is not None else report["seed"]
    if args.strict:
        selection = strict_rotation(refs, seconds, seed, args.epoch)
    else:
        selection = select_quality_epoch([i for i, r in enumerate(refs) if r], refs, seconds, seed, args.epoch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "epoch.jsonl"
        digest = _write_jsonl(stage, records(keys, seconds, selection))
        os.link(stage, args.output)
    print(json.dumps({"sha256": digest, **measure(selection, seconds)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    create.add_argument("--source", type=Path, required=True)
    create.add_argument("--additional", type=Path, required=True)
    create.add_argument("--seed", type=int, default=666)
    next_epoch = commands.add_parser("epoch")
    next_epoch.add_argument("--bundle", type=Path, required=True)
    next_epoch.add_argument("--epoch", type=int, required=True)
    next_epoch.add_argument("--seed", type=int)
    next_epoch.add_argument("--strict", action="store_true",
                            help="Use only dual-0.70 pairs; match baseline audio hours on their narrower target set")
    for cmd in (create, next_epoch):
        cmd.add_argument("--manifest", type=Path, default=MANIFEST)
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (build if args.command == "build" else rotate)(args)

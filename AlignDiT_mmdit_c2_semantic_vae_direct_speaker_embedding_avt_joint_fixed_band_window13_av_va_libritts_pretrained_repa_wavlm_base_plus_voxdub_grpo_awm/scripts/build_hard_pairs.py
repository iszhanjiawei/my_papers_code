"""Build a disjoint mining pool and freeze the Cross Speaker Short B split.

Run --prepare before mining. After mine_unstable.py, use --selected selected.jsonl
to publish the training cache. Both steps read only train and the frozen val.
"""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from aligndit.rl import cross_speaker as cs


def extra_bank(cfg, records, baseline, directory, device):
    base = baseline / "train_wavlm.npz"
    summary = json.loads((baseline / "summary.json").read_bytes())
    if hashlib.sha256(base.read_bytes()).hexdigest() != summary["speaker_bank_sha256"]["train"]:
        raise ValueError("Changed WavLM bank")
    with np.load(base, allow_pickle=False) as src:
        present = set(src["keys"].tolist())
    rows = [r for k, r in sorted(records.items()) if k not in present and r["split"] == "train" and cs._within(r, 5, 9)]
    path = directory / "additional_train_wavlm.npz"
    if not path.is_file():
        cs._extract(rows, Path(cfg.datasets.cache_root).parents[1], path, cs._speaker(device), device)
    with np.load(path, allow_pickle=False) as src:
        if sorted(src["keys"].tolist()) != [r["utterance_key"] for r in rows]:
            raise ValueError("Changed target inventory")
    return base, path


def encode(rows):
    return "".join(json.dumps(p, sort_keys=True, allow_nan=False) + "\n" for p in rows).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def freeze(path, raw):
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Refusing to overwrite a different pool at {path}")
    cs._atomic(path, raw)


def pair_fields(pair):
    return {k: pair[k] for k in ("target_key", "reference_key", "cosine", "wavlm_cosine")}


def match(records, targets, refs, vectors):
    if not targets:
        return []
    targets = sorted(targets, key=lambda k: (records[k]["num_samples"], k))
    refs = sorted(refs)
    index, cam, wav = vectors
    order = [index[k] for k in targets + refs]
    return cs._match([records[k] for k in targets], [records[k] for k in refs], cam[order], wav[order], "train")


def prepare(root, cfg, records, train, banks):
    """Reserve all natural repeats first. Mine only unseen targets, allowing ref reuse between screening shards."""
    keys, vectors = [], []
    for path in banks:
        with np.load(path, allow_pickle=False) as bank:
            if json.loads(bank["model"].item()) != cs.WAVLM:
                raise ValueError("WavLM model mismatch")
            keys.extend(bank["keys"].tolist())
            vectors.append(bank["vectors"])
    merged = io.BytesIO()
    np.savez(merged, keys=keys, vectors=np.concatenate(vectors), model=json.dumps(cs.WAVLM, sort_keys=True))
    path = root / "all_wavlm.npz"
    cs._atomic(path, merged.getvalue())
    print(f"Verifying {len(keys)} CAM++ and WavLM vectors", flush=True)
    cam, wav = cs._vectors([records[k] for k in keys], Path(cfg.datasets.speaker_embedding_cache_dir), path)
    features = ({k: i for i, k in enumerate(keys)}, cam, wav)
    originals = {p["target_key"]: pair_fields(p) for p in train}
    refs = {k for k in keys if cs._within(records[k], 2, 3)}
    targets = set(keys) - refs
    repeats = {k for k in targets if cs.adjacent_repeat(records[k])}
    natural = [p for k, p in originals.items() if k in repeats]
    free = refs - {p["reference_key"] for p in natural}
    natural.extend(match(records, repeats - originals.keys(), free, features))
    free -= {p["reference_key"] for p in natural}
    extra = sorted(targets - repeats - originals.keys(), key=lambda k: cs.seed_for(cs.SEED, "shard", k))
    # Each shard can draw a reference once. The miner additionally enforces uniqueness across the accepted set.
    candidates = []
    for i in (0, 1):
        candidates.extend(match(records, extra[i::2], free, features))
    print(f"Matched {len(natural)} repeats and {len(candidates)} new non-repeats", flush=True)
    paths = {}
    for name, rows in (("repeat_pool.jsonl", natural), ("mine_pool.jsonl", candidates)):
        for p in rows:
            cs.validate_cross_pair(records[p["target_key"]], records[p["reference_key"]], p)
        raw = encode(rows)
        freeze(root / name, raw)
        paths[name] = sha(raw)
    paths[path.name] = sha(path.read_bytes())
    freeze(root / "pool_hashes.json", encode([paths]))
    print(paths, flush=True)


def bucket(records, pair):
    return min(8, records[pair["target_key"]]["num_samples"] // 16000)


def select_repeats(records, pairs, gt, count):
    """Select by GT recognizability, then balance duration bins and prefer less frequent videos."""
    if set(gt) != {p["target_key"] for p in pairs} or any(row["edits"] < 0 or row["words"] <= 0 for row in gt.values()):
        raise ValueError("Incomplete GT screening")
    eligible = [p for p in pairs if gt[p["target_key"]]["edits"] <= 1]
    counts, videos = Counter(), Counter()

    def priority(pair):
        k = pair["target_key"]
        row = gt[k]
        return (
            row["edits"],
            pair.get("selection") == "repeat_bigram",
            counts[bucket(records, pair)],
            videos[records[k]["video_id"]],
            row["edits"] / row["words"],
            k,
        )

    chosen = []
    while eligible and len(chosen) < count:
        best = min(eligible, key=priority)
        eligible.remove(best)
        chosen.append({"selection": "repeat", **best})
        counts[bucket(records, best)] += 1
        videos[records[best["target_key"]]["video_id"]] += 1
    return chosen


def load_mined(path, candidates, records):
    from mine_unstable import grade, select

    status = json.loads(path.with_name("summary.json").read_bytes())
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    raw = path.with_name("scores.jsonl").read_bytes()
    scores = list(map(json.loads, raw.splitlines()))
    if (
        not status["finished"]
        or status["pool"] != len(candidates)
        or status["processed"] != len(scores)
        or len({p["target_key"] for p in scores}) != len(scores)
        or rows != select(scores, 800, exhausted=len(scores) == len(candidates))
        or status["selected"] != len(rows)
        or status["quota"] != 800
        or len(rows) > 800
        or (len(rows) < 800 and status["processed"] != len(candidates))
    ):
        raise ValueError("Incomplete or inconsistent mining results")
    index = {p["target_key"]: p for p in candidates}
    used_targets = {p["target_key"] for p in rows}
    used_refs = {p["reference_key"] for p in rows}
    extra, extra_gt = [], {}
    for r in scores:
        k, ref = r["target_key"], r["reference_key"]
        if pair_fields(r) != index.get(k):
            raise ValueError(f"Unverified mined pair: {k}")
        if r["tier"] == "used_reference":
            continue
        if grade(r["gt_edits"], r["edits"], r["words"]) != r["tier"]:
            raise ValueError(f"Invalid screening result: {k}")
        # Supplement natural examples from clean GT bigrams. Do not select for equal candidate WER.
        if (
            k not in used_targets
            and ref not in used_refs
            and r["gt_edits"] == 0
            and r["tier"] != "outlier"
            and cs.repeated_bigram(records[k])
        ):
            extra.append(dict(pair_fields(r), selection="repeat_bigram"))
            extra_gt[k] = {"edits": 0, "words": r["words"]}
            used_refs.add(ref)
    unstable = [dict(pair_fields(p), selection="unstable") for p in rows]
    return unstable, dict(status, scores_sha256=sha(raw)), extra, extra_gt


def assemble(records, train, natural, unstable, vectors):
    """Hold difficult pairs fixed. Retain A controls and repair any reference collisions."""
    selected = list(natural) + list(unstable)
    occupied = {p["reference_key"] for p in selected}
    if len(occupied) != len(selected) or len({p["target_key"] for p in selected}) != len(selected):
        raise ValueError("Repeated target or reference among difficult pairs")
    candidates = [p for p in train if not cs.adjacent_repeat(records[p["target_key"]])]
    if {p["target_key"] for p in candidates} & {p["target_key"] for p in unstable}:
        raise ValueError("Mined pairs overlap the control arm")
    demand = Counter(bucket(records, p) for p in selected)
    rematch = []
    source_use = Counter(records[p["target_key"]]["video_id"] for p in selected)
    for lo in range(5, 9):
        available = [p for p in candidates if bucket(records, p) == lo]
        needed = cs.TRAIN_PER_BIN - demand[lo]
        if not 0 <= needed <= len(available):
            raise ValueError(f"Infeasible duration stratum {lo}")
        # Assign each candidate its occurrence rank within its video, then break ties by reference availability.
        available.sort(key=lambda p: (p["reference_key"] in occupied, cs.seed_for(cs.SEED, "keep", p["target_key"])))
        ranks = source_use.copy()

        def order(p, ranks=ranks):
            video = records[p["target_key"]]["video_id"]
            ranks[video] += 1
            return ranks[video]

        available.sort(key=order)
        for pair in available[:needed]:
            k, ref = pair["target_key"], pair["reference_key"]
            source_use[records[k]["video_id"]] += 1
            if ref in occupied:
                rematch.append(k)
            else:
                selected.append(dict(pair_fields(pair), selection="ordinary"))
                occupied.add(ref)
    free = {k for k in vectors[0] if k not in occupied and cs._within(records[k], 2, 3)}
    repaired = match(records, rematch, free, vectors)
    selected.extend(dict(p, selection="ordinary") for p in repaired)
    selected.sort(key=lambda p: (records[p["target_key"]]["num_samples"], p["target_key"]))
    return selected, len(repaired)


def publish(args, cfg, records, train, digest):
    root = args.cache_root
    base = args.base_cache / cs.CACHE_NAME
    hashes = json.loads((root / "pool_hashes.json").read_bytes())
    for name in ("mine_pool.jsonl", "repeat_pool.jsonl", "all_wavlm.npz"):
        if sha((root / name).read_bytes()) != hashes[name]:
            raise ValueError(f"Modified hard pool: {name}")
    candidates = list(map(json.loads, (root / "mine_pool.jsonl").read_bytes().splitlines()))
    unstable, status, extra, extra_gt = load_mined(args.selected, candidates, records)
    repeats = list(map(json.loads, (root / "repeat_pool.jsonl").read_bytes().splitlines()))
    gt_raw = (root / "repeat_gt.json").read_bytes()
    gt = json.loads(gt_raw) | extra_gt
    # Exhausted searches may fill the unstable shortfall with extra repeats, then ordinary examples.
    natural = select_repeats(records, repeats + extra, gt, 1600 - len(unstable))
    path = root / "all_wavlm.npz"
    with np.load(path, allow_pickle=False) as bank:
        keys = bank["keys"].tolist()
    cam, wav = cs._vectors([records[k] for k in keys], Path(cfg.datasets.speaker_embedding_cache_dir), path)
    index = {k: i for i, k in enumerate(keys)}
    pairs, repairs = assemble(records, train, natural, unstable, (index, cam, wav))
    if len(pairs) != 8000 or len({p["reference_key"] for p in pairs}) != len(pairs):
        raise ValueError("Incomplete training pool or reused reference")
    counts = dict(Counter(p["selection"] for p in pairs))
    cs._check_hard_pool(pairs, records, counts)
    for p in pairs:
        t, r = p["target_key"], p["reference_key"]
        cs.validate_cross_pair(records[t], records[r], p)
        for field, matrix in (("cosine", cam), ("wavlm_cosine", wav)):
            if abs(matrix[index[t]] @ matrix[index[r]] - p[field]) > 1e-7:
                raise ValueError(f"Speaker cosine mismatch: {t} vs {r}")
    val = (base / "val.jsonl").read_bytes()
    raw = encode(pairs)
    directory = root / cs.CACHE_NAME
    freeze(directory / "train.jsonl", raw)
    freeze(directory / "val.jsonl", val)
    replay, _ = cs._load(cfg.datasets, records, root, "train", hard_counts=counts)
    original = json.loads((base / "summary.json").read_bytes())
    summary = {
        "provenance": original["provenance"],
        "pairs_sha256": cs._digest(raw, val),
        "train": cs._summary(replay),
        "val": original["val"],
        "hard_mining": {
            "base_pairs_sha256": digest,
            "base_val_sha256": sha(val),
            "pool_hashes": hashes,
            "selected_sha256": sha(args.selected.read_bytes()),
            "repeat_gt_sha256": sha(gt_raw),
            "counts": counts,
            "target_hard": 1600,
            "shortfall": 1600 - len(natural) - len(unstable),
            "eligible_gt_zero_bigrams": len(extra),
            "mining_status": status,
            "repeat_gt_edits": dict(Counter(gt[p["target_key"]]["edits"] for p in natural)),
            "ordinary_reference_repairs": repairs,
            "retained_control_targets": len({p["target_key"] for p in train} & {p["target_key"] for p in pairs}),
        },
    }
    freeze(directory / "summary.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    cs.read_cross_splits(cfg, root)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-cache", type=Path, default=Path("runs/grpo_awm/cache"))
    p.add_argument("--cache-root", type=Path, default=Path("runs/grpo_awm/cache_hard"))
    p.add_argument("--device", default="cuda:0")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--selected", type=Path)
    args = p.parse_args()
    cfg = OmegaConf.load(Path(cs.__file__).resolve().parents[1] / "config/finetune_voxdub_repa.yaml")
    if args.cache_root.resolve() == args.base_cache.resolve():
        p.error("Use an independent cache for B.")
    train, _, records, digest = cs.read_cross_splits(cfg, args.base_cache)
    base = args.base_cache / cs.CACHE_NAME
    if args.extract or args.prepare:
        banks = extra_bank(cfg, records, base, args.cache_root, args.device)
    if args.prepare:
        prepare(args.cache_root, cfg, records, train, banks)
    if args.selected:
        publish(args, cfg, records, train, digest)


if __name__ == "__main__":
    main()

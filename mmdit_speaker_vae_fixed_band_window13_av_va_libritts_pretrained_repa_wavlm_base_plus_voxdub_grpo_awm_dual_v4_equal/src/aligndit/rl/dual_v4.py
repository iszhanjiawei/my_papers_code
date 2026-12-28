"""Train and validate on two reference duration ranges, exclusively in VoxDub train/val."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import random

import numpy as np

from aligndit.rl.cross_speaker import CLOCKS, WAVLM, _atomic, _summary, _within, read_cross_splits, validate_cross_pair
from aligndit.rl.experiment_data import _words, formal_training_batches, overlapping_text

SEED = 666
TRAIN_SIZE = 4000
DEV_SHORT = 64
ORIGINAL = "a5f28e462aeec7b25a41a72eaa81cb53573e6ae8f044d0d4cac414e52a9a0b6d"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(rows):
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def read(path):
    return json.loads(path.read_bytes())


def save_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        _atomic(path, raw)


def source(config, cache):
    base, dev, records, digest = read_cross_splits(config, cache.parent / "cache")
    if digest != ORIGINAL:
        raise ValueError("Expected the ordinary VoxDub training pairs")
    folder = cache / "short"
    edges = read(cache / "source_edges.json")
    refs = [json.loads(line) for line in (folder / "refs.jsonl").read_bytes().splitlines()]
    index = sha(folder / "refs.jsonl")
    for stage in ("svae", "camp", "wavlm"):
        receipt = read(folder / (stage + ".verified.json"))
        if receipt["refs_sha256"] != index or receipt["references"] != len(refs):
            raise ValueError(f"Mismatched {stage} receipt")
    for ref in refs:
        k = ref["utterance_key"]
        p = records[ref["parent_key"]]
        start, end = ref["start_sample"], ref["end_sample"]
        h, t, n = edges[ref["parent_key"]]
        if (
            ref["split"] != p["split"]
            or ref["video_id"] != p["video_id"]
            or k in records
            or ref["text"] != p["text"]
            or ref["parent_sha256"] != p["audio_sha256"]
            or k != f"{p['utterance_key']}_R{start}_{end}"
            or end - start != ref["num_samples"]
            or not (0 <= start <= (h - 100) * 16 and 0 <= n - end <= (t - 100) * 16)
            or Path(ref["media_audio"]) != folder / "audio" / (k + ".wav")
            or Path(ref["latent_relative_path"]) != folder / "latents" / (k + ".npy")
        ):
            raise ValueError(f"Invalid cropped prompt {k}")
        records[k] = dict(ref, short_camp_root=str(folder / "camp"))
    return base, dev, records, edges, refs


def diverse(rows, rng):
    rng.shuffle(rows)
    counts = Counter()

    def rank(row):
        counts[row["video_id"]] += 1
        return counts[row["video_id"]]

    return sorted(rows, key=rank)


def vector_bank(paths):
    bank = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if json.loads(data["model"].item()) != WAVLM:
                raise ValueError(path)
            bank.update(zip(data["keys"].tolist(), data["vectors"], strict=True))
    return bank


def match(targets, refs, bank, camp, quotas, limit, rng):
    def load(row):
        key = row["utterance_key"]
        root = Path(row.get("short_camp_root", camp))
        return np.load(root / (key + ".npy"), allow_pickle=False), bank[key]

    def unit(a):
        a = np.stack(a).astype("float64")
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        if not np.isfinite(a).all():
            raise ValueError("Invalid speaker bank")
        return a

    with ThreadPoolExecutor(12) as pool:
        cam, wav = map(unit, zip(*pool.map(load, refs + targets)))
    n = len(refs)
    used = np.zeros(n, dtype=int)
    vids = np.array([r["video_id"] for r in refs])
    sizes = {k: np.array([r[k] for r in refs]) for k, _ in CLOCKS}
    tokens = [_words(r["text"]) for r in refs]
    pairs = []
    remaining = list(quotas)
    for offset in range(0, len(targets), 128):
        idx = n + offset
        a = cam[idx : idx + 128] @ cam[:n].T
        b = wav[idx : idx + 128] @ wav[:n].T
        for i, row in enumerate(targets[offset : offset + 128]):
            bucket = min(8, row["num_samples"] // 16000) - 5
            if not remaining[bucket]:
                continue
            ok = (a[i] <= 0.15) & (b[i] <= 0.15) & (used < limit) & (vids != row["video_id"])
            for k, _ in CLOCKS:
                ok &= 3 * sizes[k] <= row[k]
            choices = np.flatnonzero(ok)
            if not len(choices):
                continue
            words = _words(row["text"])
            bigrams = set(zip(words, words[1:]))
            # Use the least repeated feasible prompt. Break ties with the fixed RNG.
            choices = sorted(rng.sample(choices.tolist(), len(choices)), key=used.__getitem__)
            j = next(
                (
                    j
                    for j in choices
                    if not overlapping_text(words, tokens[j]) and bigrams.isdisjoint(zip(tokens[j], tokens[j][1:]))
                ),
                None,
            )
            if j is None:
                continue
            used[j] += 1
            remaining[bucket] -= 1
            pairs.append(
                dict(
                    target_key=row["utterance_key"],
                    reference_key=refs[j]["utterance_key"],
                    cosine=float(a[i, j]),
                    wavlm_cosine=float(b[i, j]),
                    ref_regime="short",
                )
            )
        if not any(remaining):
            break
    if any(remaining):
        raise ValueError(f"Unfilled short quotas {remaining}, used {Counter(used)}")
    return pairs


def prepare(config, cache):
    base, dev, records, edges, refs = source(config, cache)
    rng = random.Random(SEED)
    base_index = {p["target_key"]: p for p in base}
    standard = []
    for lo, count in zip(range(5, 9), (1500, 850, 850, 800), strict=True):
        choices = [records[k] for k in base_index if min(edges[k][:2]) >= 100 and min(8, edges[k][2] // 16000) == lo]
        standard += [base_index[r["utterance_key"]] for r in diverse(choices, rng)[:count]]
    excluded = {p["target_key"] for p in standard}
    bank_train = cache.parent / "cache_hard/all_wavlm.npz"
    bank_val = cache.parent / "cache/voxdub_cross_speaker_short_v1/val_wavlm.npz"
    if (
        sha(bank_train) != "cc015da094622f2af6ccafd9dadf15f68b616051ef21270d4242b0dc7ac804e5"
        or sha(bank_val) != "35ba5b3d6a5963ea14cdb7abb5a73d8fa9ee7436f0900f8757270c7fc0718787"
    ):
        raise ValueError("Changed VoxDub speaker vectors")
    bank = vector_bank((bank_train, bank_val, cache / "short/wavlm.npz"))
    report = {}
    for split, regular, quotas, limit in [
        ("train", standard, (2000, 1100, 600, 300), 3),
        ("val", dev, (16, 24, 14, 10), 5),
    ]:
        targets = [
            records[k]
            for k, (h, t, n) in edges.items()
            if k not in excluded and min(h, t) >= 100 and records[k]["split"] == split and _within(records[k], 5, 9)
        ]
        prompts = [records[r["utterance_key"]] for r in refs if r["split"] == split]
        print(f"{split}: matching {len(targets)} eligible targets to {len(prompts)} prompts", flush=True)
        short = match(
            diverse(targets, rng), prompts, bank, config.datasets.speaker_embedding_cache_dir, quotas, limit, rng
        )
        standard_rows = [
            dict(
                target_key=p["target_key"],
                reference_key=p["reference_key"],
                cosine=p["cosine"],
                wavlm_cosine=p["wavlm_cosine"],
                ref_regime="standard",
            )
            for p in regular
        ]
        combined = short + standard_rows
        enriched = validate(combined, records, edges, split)
        report[split] = {
            tag: _summary([p for p in enriched if p["ref_regime"] == tag]) for tag in ("short", "standard")
        }
        save_once(cache / (split + ".jsonl"), dump(combined))
    names = [
        "source_edges.json",
        "short/refs.jsonl",
        "short/svae.verified.json",
        "short/camp.verified.json",
        "short/wavlm.verified.json",
        "train.jsonl",
        "val.jsonl",
    ]
    report.update(base=ORIGINAL, seed=SEED, files={k: sha(cache / k) for k in names})
    save_once(cache / "summary.json", (json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report, indent=2))


def validate(rows, records, edges, split):
    train = split == "train"
    expected = {"short": TRAIN_SIZE, "standard": TRAIN_SIZE} if train else {"short": DEV_SHORT, "standard": 104}
    if Counter(p["ref_regime"] for p in rows) != expected:
        raise ValueError("Incorrect reference regime counts")
    if len({(p["target_key"], None if train else p["ref_regime"]) for p in rows}) != len(rows):
        raise ValueError("Duplicate target in training or within a validation regime")
    out = []
    uses = Counter()
    for p in rows:
        t, r = records[p["target_key"]], records[p["reference_key"]]
        short = p["ref_regime"] == "short"
        validate_cross_pair(t, r, p)
        uses[p["reference_key"]] += 1
        if (
            t["split"] != split
            or short != ("parent_key" in r)
            or ((train or short) and min(edges[p["target_key"]][:2]) < 100)
            or uses[p["reference_key"]] > ((3 if train else 5) if short else (1 if train else 2))
        ):
            raise ValueError(p)
        out.append(
            dict(
                p,
                protocol="s2",
                target_text=t["text"],
                reference_text=r["text"],
                seconds=t["num_samples"] / 16000,
                reference_seconds=r["num_samples"] / 16000,
            )
        )
    return out


def read_dual(config, cache):
    meta = read(cache / "summary.json")
    for file, expected in meta["files"].items():
        if sha(cache / file) != expected:
            raise ValueError(f"Changed data: {file}")
    _, _, records, edges, _ = source(config, cache)
    groups = []
    for split in ("train", "val"):
        rows = [json.loads(s) for s in (cache / (split + ".jsonl")).read_bytes().splitlines()]
        groups.append(validate(rows, records, edges, split))
    return groups[0], groups[1], records, sha(cache / "summary.json")


def batches(pairs, size, seed):
    if size % 2:
        raise ValueError("Dual-reference training needs an even batch size")
    streams = [
        formal_training_batches([p for p in pairs if p["ref_regime"] == tag], size // 2, 0, seed)
        for tag in ("short", "standard")
    ]
    for first, second in zip(*streams):
        yield first + second


if __name__ == "__main__":
    from omegaconf import OmegaConf

    project = Path(__file__).resolve().parents[3]
    cfg = OmegaConf.load(project / "src/aligndit/config/finetune_voxdub_repa.yaml")
    directory = project / "runs/grpo_awm/cache_dual_v4"
    prepare(cfg, directory)
    read_dual(cfg, directory)

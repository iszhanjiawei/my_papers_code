"""Freeze cross-video, short-reference pairs from VoxDub train and val only."""

import hashlib
import io
import itertools
import json
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from aligndit.rl.experiment_data import MAX_TEXT_MATCH, SEED, _read_manifests, _words, overlapping_text, seed_for


CACHE_NAME = "voxdub_cross_speaker_short_v1"
CLOCKS = (("num_samples", 16000), ("latent_frames", 40), ("mouth_frames", 25))
COSINE_LIMIT = 0.15
TRAIN_PER_BIN = 2000
WAVLM = {
    "wavlm_large_finetune.pth": "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    "wavlm_large_s3prl.pt": "e571ada7ad695d0e9d58a221061ac49574da2af8803d83823ebe5ad72f87b139",
}


def _within(row, low, high):
    return all(low * hz <= row[k] <= high * hz for k, hz in CLOCKS)


def _pool(records, split):
    """Sample evenly within duration strata, preferring never-used source videos."""
    rows = [records[k] for k in sorted(records) if records[k]["split"] == split]
    refs = [r for r in rows if _within(r, 2, 3)]
    targets = [r for r in rows if _within(r, 5, 9)]
    if split == "train":
        selected = []
        for lo in range(5, 9):
            group = [r for r in targets if min(8, r["num_samples"] // 16000) == lo]
            rng = np.random.default_rng(seed_for(SEED, "target", lo))
            rng.shuffle(group)
            counts = Counter()

            def order(row, counts=counts):
                counts[row["video_id"]] += 1
                return counts[row["video_id"]]

            group.sort(key=order)
            if len(group) < TRAIN_PER_BIN:
                raise ValueError(f"Insufficient train targets in bin {lo}")
            selected.extend(group[:TRAIN_PER_BIN])
        targets = selected
    return targets, refs


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        tmp.write_bytes(data)
        tmp.replace(path)


def _speaker(device):
    from f5_tts.eval.ecapa_tdnn import ECAPA_TDNN_SMALL

    root = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data")
    for name, expected in WAVLM.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected WavLM speaker checkpoint: {name}")
    model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", wavlm_ckpt_path=str(root / "wavlm_large_s3prl.pt"))
    state = torch.load(root / "wavlm_large_finetune.pth", map_location="cpu", weights_only=True)["model"]
    del state["loss_calculator.projection.weight"]
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def _extract(rows, root, dest, model, device):
    """Use exactly equal sample counts per batch. No padding or truncation."""
    import soundfile as sf

    def wave(row):
        raw = (root / row["media_audio"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["audio_sha256"]:
            raise ValueError(f"Changed VoxDub audio: {row['utterance_key']}")
        x, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if sr != 16000 or x.shape != (row["num_samples"],) or not np.isfinite(x).all():
            raise ValueError(row["utterance_key"])
        return x

    ordered = sorted(rows, key=lambda r: r["num_samples"])
    batches = defaultdict(list)
    for r in ordered:
        batches[r["num_samples"]].append(r)
    vectors = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        count = 0
        for group in batches.values():
            for start in range(0, len(group), 24):
                x = np.stack(list(pool.map(wave, group[start : start + 24])))
                vec = model(torch.from_numpy(x).to(device)).float().cpu().numpy()
                if not np.isfinite(vec).all() or vec.shape != (len(x), 256) or np.any(np.linalg.norm(vec, axis=1) == 0):
                    raise ValueError("Invalid WavLM speaker vector")
                vectors.append(vec)
                count += len(vec)
                if count // 500 != (count - len(vec)) // 500 or count == len(rows):
                    print(f"{dest.name} WavLM {count}/{len(rows)}", flush=True)
    buf = io.BytesIO()
    np.savez(
        buf,
        keys=[r["utterance_key"] for r in ordered],
        vectors=np.concatenate(vectors),
        model=json.dumps(WAVLM, sort_keys=True),
    )
    _atomic(dest, buf.getvalue())


def _prepare(config, cache_root, device):
    records, _ = _read_manifests(config.datasets)
    directory = Path(cache_root) / CACHE_NAME
    model = None
    for split in ("val", "train"):
        dest = directory / f"{split}_wavlm.npz"
        if not dest.exists():
            if model is None:
                model = _speaker(device)
            targets, refs = _pool(records, split)
            _extract(targets + refs, Path(config.datasets.cache_root).parents[1], dest, model, device)


def validate_cross_pair(target, reference, pair):
    """Apply the same hard constraints when sampling and when replaying a pair."""
    short = pair.get("ref_regime") == "short"
    low, high = (1.6, 2) if short else (2, 3)
    if short:
        if (not reference.get("parent_key") or min(reference["head_ms"], reference["tail_ms"]) < 100
                or any(3 * reference[k] > target[k] for k, _ in CLOCKS)):
            raise ValueError("Short-reference provenance, margins or fraction invalid")
    if (
        target["split"] not in ("train", "val")
        or target["split"] != reference["split"]
        or target["video_id"] == reference["video_id"]
        or pair.get("target_key") != target["utterance_key"]
        or pair.get("reference_key") != reference["utterance_key"]
        or pair.get("protocol", "s2") != "s2"
        or not _within(target, 5, 9)
        or not _within(reference, low, high)
        or any(target[k] + reference[k] > 12 * hz or 7 * reference[k] > 3 * target[k] for k, hz in CLOCKS)
        or any(
            not isinstance(pair.get(field), (int, float)) or not -1 <= pair[field] <= COSINE_LIMIT
            for field in ("cosine", "wavlm_cosine")
        )
        or overlapping_text(_words(target["text"]), _words(reference["text"]))
    ):
        raise ValueError(f"Invalid cross-speaker pair: {pair}")


def _scores(rows, refs, camp, wav):
    n = len(rows)
    a = camp[:n] @ camp[n:].T
    b = wav[:n] @ wav[n:].T
    eligible = (a <= COSINE_LIMIT) & (b <= COSINE_LIMIT)
    for field, hz in CLOCKS:
        t = np.array([r[field] for r in rows])[:, None]
        r = np.array([r[field] for r in refs])[None, :]
        eligible &= (r + t <= 12 * hz) & (7 * r <= 3 * t)
    eligible &= np.array([r["video_id"] for r in rows])[:, None] != np.array([r["video_id"] for r in refs])[None, :]
    return a, b, eligible


def _vectors(rows, camp_dir, wav_path):
    keys = [r["utterance_key"] for r in rows]

    def load_camp(k):
        vec = np.load(camp_dir / (k + ".npy"), allow_pickle=False)
        if vec.shape != (192,) or vec.dtype != np.float32 or abs(np.linalg.norm(vec) - 1) > 1e-4:
            raise ValueError(f"Invalid CAM++ vector: {k}")
        return vec

    with ThreadPoolExecutor(max_workers=16) as pool:
        camp = np.stack(list(pool.map(load_camp, keys)))
    with np.load(wav_path, allow_pickle=False) as data:
        index = {k: i for i, k in enumerate(data["keys"].tolist())}
        if (
            sorted(keys) != sorted(index)
            or data["vectors"].shape != (len(keys), 256)
            or json.loads(data["model"].item()) != WAVLM
        ):
            raise ValueError("Mismatched WavLM speaker bank")
        wav = data["vectors"][[index[k] for k in keys]]

    def normalize(x):
        x = x.astype(np.float64)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(x).all() or np.any(norms == 0):
            raise ValueError("Invalid speaker vectors")
        return x / norms

    return normalize(camp), normalize(wav)


def _match(targets, refs, camp, wav, split):
    """Train greedily in order of growing duration slack. Dev uses minimum-cost assignment with a costly second slot."""
    from scipy.optimize import linear_sum_assignment

    n = len(targets)
    limit = 1 if split == "train" else 2
    rng = np.random.default_rng(seed_for(SEED, "references", split))
    used = np.zeros(len(refs), dtype=np.int32)
    pairs = []
    block_size = 128 if split == "train" else n
    for start in range(0, n, block_size):
        chunk = targets[start : start + block_size]
        select = np.r_[start : start + len(chunk), n : len(camp)]
        a, b, ok = _scores(chunk, refs, camp[select], wav[select])
        if split == "val":
            for i, j in zip(*ok.nonzero(), strict=True):
                if overlapping_text(_words(chunk[i]["text"]), _words(refs[j]["text"])):
                    ok[i, j] = False
            matrix = np.where(ok, rng.random(ok.shape), np.inf)
            _, indices = linear_sum_assignment(np.concatenate([matrix, matrix + len(chunk)], axis=1))
            indices %= len(refs)
        for i, row in enumerate(chunk):
            if split == "val":
                j = indices[i]
            else:
                choices = np.flatnonzero(ok[i] & (used < limit))
                rng.shuffle(choices)
                j = next(
                    (idx for idx in choices if not overlapping_text(_words(row["text"]), _words(refs[idx]["text"]))),
                    None,
                )
                if j is None:
                    raise ValueError(f"Unmatched target {row['utterance_key']}")
            used[j] += 1
            pairs.append(
                {
                    "target_key": row["utterance_key"],
                    "reference_key": refs[j]["utterance_key"],
                    "cosine": float(a[i, j]),
                    "wavlm_cosine": float(b[i, j]),
                }
            )
    return pairs


def adjacent_repeat(row):
    """Adjacent repetition of a one- to five-word span in the original transcript."""
    words = row["text_norm"].split()
    return any(
        words[i : i + length] == words[i + length : i + 2 * length]
        for length in range(1, 6)
        for i in range(len(words) - 2 * length + 1)
    )


def repeated_bigram(row):
    words = row["text_norm"].split()
    return len(set(itertools.pairwise(words))) < len(words) - 1


def _check_hard_pool(pairs, records, counts):
    keys = [p["target_key"] for p in pairs]
    bins = Counter(min(8, records[k]["num_samples"] // 16000) for k in keys)
    labels = Counter(p["selection"] for p in pairs)
    if (
        len(set(keys)) != len(keys)
        or bins != {i: TRAIN_PER_BIN for i in range(5, 9)}
        or dict(labels) != counts
        or set(labels) - {"ordinary", "repeat", "repeat_bigram", "unstable"}
        or any(
            records[p["target_key"]]["split"] != "train"
            or adjacent_repeat(records[p["target_key"]]) != (p["selection"] == "repeat")
            or (p["selection"] == "repeat_bigram" and not repeated_bigram(records[p["target_key"]]))
            for p in pairs
        )
    ):
        raise ValueError("Invalid hard-mined training pool")


def _load(ds, records, cache_root, split, *, build=False, hard_counts=None):
    directory = Path(cache_root) / CACHE_NAME
    path = directory / f"{split}.jsonl"
    targets, refs = _pool(records, split)
    targets.sort(key=lambda r: r["num_samples"])
    if build:
        wav = directory / f"{split}_wavlm.npz"
        camp, spk = _vectors(targets + refs, Path(ds.speaker_embedding_cache_dir), wav)
        pairs = _match(targets, refs, camp, spk, split)
        for p in pairs:
            validate_cross_pair(records[p["target_key"]], records[p["reference_key"]], p)
        raw = "".join(json.dumps(p, sort_keys=True, allow_nan=False) + "\n" for p in pairs).encode()
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Changed pair pool: {path}")
        _atomic(path, raw)
    raw = path.read_bytes()
    pairs = list(map(json.loads, raw.splitlines()))
    if hard_counts is not None and split == "train":
        _check_hard_pool(pairs, records, hard_counts)
    elif [p["target_key"] for p in pairs] != [r["utterance_key"] for r in targets]:
        raise ValueError("Incomplete or inconsistent target pool")
    counts = Counter(p["reference_key"] for p in pairs)
    if not counts or max(counts.values()) > (1 if split == "train" else 2):
        raise ValueError("Exceeded reference reuse limit")
    for pair in pairs:
        t, r = records[pair["target_key"]], records[pair["reference_key"]]
        validate_cross_pair(t, r, pair)
        pair.update(
            target_text=t["text"],
            reference_text=r["text"],
            seconds=t["num_samples"] / 16000,
            reference_seconds=r["num_samples"] / 16000,
            protocol="s2",
        )
    return pairs, raw


def read_cross_dev(config, cache_root):
    _, val, records, _ = read_cross_splits(config, cache_root)
    return val, records


def _digest(train, val):
    return hashlib.sha256(train + val).hexdigest()


def _contract(ds, hashes):
    return {
        "manifests": hashes,
        "seed": SEED,
        "train_per_bin": TRAIN_PER_BIN,
        "identity": "different source videos with both speaker cosines screened; no verified identity or channel labels",
        "cosine_limit": COSINE_LIMIT,
        "max_text_match": MAX_TEXT_MATCH,
        "target_seconds": [5, 9],
        "reference_seconds": [2, 3],
        "max_total_seconds": 12,
        "max_reference_fraction": 0.30,
        "clocks": dict(CLOCKS),
        "camp_checkpoint": ds.speaker_embedding_checkpoint_sha256,
        "wavlm": WAVLM,
    }


def read_cross_splits(config, cache_root: Path):
    """Use a frozen training pool and held-out validation pool. Never touch the test split."""
    records, hashes = _read_manifests(config.datasets)
    directory = Path(cache_root) / CACHE_NAME
    summary_path = directory / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Prepare {directory} with python -m aligndit.rl.cross_speaker --cache-root {cache_root}"
        )
    summary = json.loads(summary_path.read_bytes())
    if summary["provenance"] != _contract(config.datasets, hashes):
        raise ValueError("Incompatible cross-speaker cache")
    hard = summary.get("hard_mining")
    train, t_raw = _load(config.datasets, records, cache_root, "train", hard_counts=hard["counts"] if hard else None)
    val, v_raw = _load(config.datasets, records, cache_root, "val")
    if hard and hashlib.sha256(v_raw).hexdigest() != hard["base_val_sha256"]:
        raise ValueError("Hard mining changed the frozen validation set")
    digest = _digest(t_raw, v_raw)
    if digest != summary["pairs_sha256"]:
        raise ValueError("Changed cross-speaker pairing manifest")
    return train, val, records, digest


def _summary(pairs):
    counts = Counter(p["reference_key"] for p in pairs)
    bins = Counter(min(8, int(p["seconds"])) for p in pairs)
    total = np.array([p["seconds"] + p["reference_seconds"] for p in pairs])
    frac = np.array([p["reference_seconds"] for p in pairs]) / total
    return {
        "pairs": len(pairs),
        "unique_references": len(counts),
        "max_reference_uses": max(counts.values()),
        "unique_target_videos": len({p["target_key"].split("/")[1] for p in pairs}),
        "unique_reference_videos": len({k.split("/")[1] for k in counts}),
        "max_cosines": {k: max(p[k] for p in pairs) for k in ("cosine", "wavlm_cosine")},
        "target_bins": dict(sorted(bins.items())),
        "mean_reference_fraction": float(frac.mean()),
        "max_reference_fraction": float(frac.max()),
        "max_total_seconds": float(total.max()),
    }


def main():
    import argparse

    from omegaconf import OmegaConf

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, default=Path("runs/grpo_awm/cache"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "config/finetune_voxdub_repa.yaml")
    directory = args.cache_root / CACHE_NAME
    path = directory / "summary.json"
    if not path.exists():
        ds = config.datasets
        meta = json.loads((Path(ds.speaker_embedding_cache_dir) / "metadata.json").read_bytes())
        if (
            meta["status"] != "complete"
            or meta["manifest_sha256"] != ds.expected_inventory_sha256
            or meta["model_id"] != ds.speaker_embedding_model_id
            or meta["checkpoint_sha256"] != ds.speaker_embedding_checkpoint_sha256
        ):
            raise ValueError("Unexpected CAM++ cache provenance")
        _prepare(config, args.cache_root, args.device)
        records, hashes = _read_manifests(config.datasets)
        val, v_raw = _load(config.datasets, records, args.cache_root, "val", build=True)
        train, t_raw = _load(config.datasets, records, args.cache_root, "train", build=True)
        summary = {
            "provenance": _contract(config.datasets, hashes),
            "pairs_sha256": _digest(t_raw, v_raw),
            "speaker_bank_sha256": {
                key: hashlib.sha256((directory / f"{key}_wavlm.npz").read_bytes()).hexdigest()
                for key in ("train", "val")
            },
            "train": _summary(train),
            "val": _summary(val),
        }
        _atomic(path, (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    read_cross_splits(config, args.cache_root)
    print(path.read_text())


if __name__ == "__main__":
    main()

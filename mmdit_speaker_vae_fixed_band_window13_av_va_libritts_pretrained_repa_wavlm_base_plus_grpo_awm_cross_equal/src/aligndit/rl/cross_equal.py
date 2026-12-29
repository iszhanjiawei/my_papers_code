"""Cross-video CelebV-Dub pairs. Never use the historical same-role pool in this run."""

import hashlib
import json
import os
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from aligndit.rl.experiment_data import formal_training_batches, seed_for

TRAIN_SHA = "0d16d5c8f00eb25ee51c7de604299a37cace1bc0e65b7127a45420c433b4d395"
SETTINGS = {"short": (160, 200, 25), "standard": (201, 300, 30)}
QUOTAS = {
    "train": {"short": (2000, 1100, 600, 300), "standard": (1500, 850, 850, 800)},
    "dev": {"short": (64, 35, 19, 10), "standard": (48, 27, 27, 26)},
}
HZ = (16000, 25, 40, 40)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_of(video):
    return "dev" if seed_for("rl-dev-video-v1", video) % 20 == 0 else "train"


def source(root):
    manifest = root / "CelebVDub_svae1000k_sample_seed666_fp32/manifests/train.jsonl"
    if sha(manifest) != TRAIN_SHA:
        raise ValueError("Expected the original CelebV-Dub training manifest")
    test = {p.name for p in (root / "CelebVDub/video/test").iterdir() if p.is_dir()}
    if not test:
        raise ValueError("Missing held-out video IDs")
    # Read only IDs for exclusion. Audio and model results never enter the sampler.
    datasets = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/datasets")
    for release, count in [("CrossDub-Bench/v4_margin100_listening1000", 1000), ("CelebV-Dub/test_sets/v4", 213)]:
        rows = (datasets / release / "setting2/inference.jsonl").read_bytes().splitlines()
        if len(rows) != count:
            raise ValueError(release)
        for row in map(json.loads, rows):
            test.update(row[field].split("/")[1] for field in ("id", "reference_id"))
    with manifest.open() as f:
        return {r["utterance_key"]: r for r in map(json.loads, f) if r["video_id"] not in test}


def clocks(row, target):
    video = row["video_frames_25hz"]
    return (
        row["original_num_samples"],
        video,
        row["latent_frames"],
        (video * 8 + 4) // 5 if target else row["latent_frames"],
    )


def within(row, regime=None):
    lo, hi = (500, 900) if regime is None else SETTINGS[regime][:2]
    return all(lo * hz <= 100 * n <= hi * hz for n, hz in zip(clocks(row, regime is None), HZ))


def words(text):
    return re.findall(r"[^\W_]+", text.lower().replace("'", "").replace("’", ""))


def similar_text(a, b):
    a, b = sorted((words(a), words(b)), key=len)
    if not a:
        return True
    cmp = SequenceMatcher(None, a, b, autojunk=False)
    return (
        cmp.find_longest_match().size == len(a)
        or cmp.ratio() >= 0.8
        or not set(zip(a, a[1:])).isdisjoint(zip(b, b[1:]))
    )


def validate(t, r, p):
    regime = p["ref_regime"]
    if (
        p.get("protocol") != "s2"
        or t["video_id"] == r["video_id"]
        or split_of(t["video_id"]) != split_of(r["video_id"])
        or not within(t)
        or not within(r, regime)
        or t["utterance_key"] != p["target_key"]
        or r["utterance_key"] != p["reference_key"]
        or not all(-1 <= p[k] <= 0.15 for k in ("cosine", "wavlm_cosine"))
        or similar_text(t["text"], r["text"])
    ):
        raise ValueError(f"Invalid cross-speaker pair {p}")
    for a, b, hz in zip(clocks(t, True), clocks(r, False), HZ):
        if a + b > 12 * hz or b * 100 > SETTINGS[regime][2] * (a + b):
            raise ValueError(f"Invalid durations {p}")
    if len(t["text"]) + len(r["text"]) + 3 > clocks(t, True)[-1] + r["latent_frames"]:
        raise ValueError("Text would extend the requested duration")


def read_equal(root, cache):
    folder = cache / "cross_equal"
    meta = json.loads((folder / "summary.json").read_bytes())
    for name, digest in meta["files"].items():
        if sha(cache / name) != digest:
            raise ValueError(f"Changed {name}")
    rows = source(root)
    result = []
    for split, quotas in QUOTAS.items():
        pairs = []
        with (folder / (split + ".jsonl")).open() as f:
            for p in map(json.loads, f):
                t, r = rows[p["target_key"]], rows[p["reference_key"]]
                validate(t, r, p)
                if split_of(t["video_id"]) != split:
                    raise ValueError("Incorrect split")
                pairs.append(
                    dict(
                        p,
                        target_text=t["text"],
                        reference_text=r["text"],
                        seconds=t["duration_seconds"],
                        reference_seconds=r["duration_seconds"],
                    )
                )
        for key in ("target_key", "reference_key"):
            if len({p[key] for p in pairs}) != len(pairs):
                raise ValueError("Reused utterance")
        counts = Counter((p["ref_regime"], min(int(p["seconds"]), 8)) for p in pairs)
        expected = {(regime, 5 + i): q for regime, sizes in quotas.items() for i, q in enumerate(sizes)}
        if counts != expected:
            raise ValueError(counts)
        result.append(pairs)
    return result[0], result[1], sha(folder / "summary.json")


def balanced_batches(pairs, seed):
    streams = [
        formal_training_batches([p for p in pairs if p["ref_regime"] == regime], 4, 0, seed) for regime in SETTINGS
    ]
    for short, standard in zip(*streams):
        yield short + standard

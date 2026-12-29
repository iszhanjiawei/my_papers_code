"""Build natural, unmodified cross-speaker CelebV-Dub pairs for both reference regimes."""

import itertools
import json
import os
import random
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from aligndit.rl.cross_equal import (
    HZ,
    QUOTAS,
    SETTINGS,
    TRAIN_SHA,
    balanced_batches,
    clocks,
    read_equal,
    sha,
    source,
    split_of,
    validate,
    within,
    words,
)
from celeb_vectors import CACHE, MANIFEST, ROOT, WAVLM, waveform

OUT = CACHE / "cross_equal"


def publish(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to change existing inputs {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, path)


def scan(row):
    x = waveform(row)
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    energy = 10 * np.log10(1e-10 + (frames * frames).mean(1))
    low = energy < np.quantile(energy, 0.75) - 18
    return row["utterance_key"], [int(low.argmin()) * 10, int(low[::-1].argmin()) * 10, len(x)]


def margins():
    path = CACHE / "source_edges.json"
    if not path.exists():
        with ThreadPoolExecutor(12) as pool, MANIFEST.open() as f:
            edges = dict(pool.map(scan, map(json.loads, f)))
        publish(path, (json.dumps(edges, sort_keys=True, separators=(",", ":")) + "\n").encode())
    return json.loads(path.read_bytes())


def features(rows):
    bank = {}
    for idx in range(2):
        with np.load(CACHE / f"wavlm/bank_{idx}.npz", allow_pickle=False) as f:
            if str(f["manifest"]) != TRAIN_SHA or json.loads(str(f["weights"])) != WAVLM:
                raise ValueError("Unexpected WavLM bank")
            bank.update(zip(f["keys"].tolist(), f["vectors"], strict=True))

    def load(r):
        rel = r["video_relative_path"]
        cam = np.load(ROOT / "CelebVDub/campplus_spk_emb_zh_en_16k" / rel, allow_pickle=False)
        return cam.reshape(192), bank[r["utterance_key"]].reshape(256)

    with ThreadPoolExecutor(16) as pool:
        arrays = [np.stack(x) for x in zip(*pool.map(load, rows))]
    for a in arrays:
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        if not np.isfinite(a).all():
            raise ValueError("Invalid speaker features")
    return arrays


def priority(rows, edges, rng):
    def margin(r):
        h, t, _ = edges[r["utterance_key"]]
        return min(100, h, t), min(h, 100) + min(t, 100)

    rng.shuffle(rows)
    rows.sort(key=margin, reverse=True)
    seen = Counter()

    def rank(r):
        seen[r["video_id"]] += 1
        return seen[r["video_id"]]

    rows.sort(key=rank)
    return rows


def pair_split(rows, edges, split):
    rng = random.Random(666)
    pool = [r for r in rows.values() if split_of(r["video_id"]) == split and words(r["text"])]
    by_kind = {reg: priority([r for r in pool if within(r, reg)], edges, rng) for reg in SETTINGS}
    targets = priority([r for r in pool if within(r)], edges, rng)
    refs = by_kind["short"] + by_kind["standard"]
    print(split, "candidates", len(targets), len(refs), flush=True)
    cam, wav = features(refs + targets)
    n = len(refs)
    videos = np.array([r["video_id"] for r in refs])
    sizes = np.array([clocks(r, False) for r in refs]).T
    used = np.zeros(n, dtype=bool)
    remaining = {reg: list(q) for reg, q in QUOTAS[split].items()}
    pairs = []
    for i in range(0, len(targets), 96):
        a = cam[n + i : n + i + 96] @ cam[:n].T
        b = wav[n + i : n + i + 96] @ wav[:n].T
        for k, t in enumerate(targets[i : i + 96]):
            slot = min(int(t["duration_seconds"]), 8) - 5
            options = [reg for reg in SETTINGS if remaining[reg][slot]]
            if not options:
                continue
            # Allocate both regimes across the same diversity ranks.
            chosen = rng.choices(options, [remaining[reg][slot] for reg in options])[0]
            ok = (~used) & (a[k] <= 0.15) & (b[k] <= 0.15) & (videos != t["video_id"])
            boundary = len(by_kind["short"])
            if chosen == "short":
                ok[boundary:] = False
            else:
                ok[:boundary] = False
            for col, ts, hz in zip(sizes, clocks(t, True), HZ):
                ok &= (ts + col <= hz * 12) & (100 * col <= SETTINGS[chosen][2] * (ts + col))
            indices = np.flatnonzero(ok)
            # Randomize among highly ranked references to avoid always choosing the same source order.
            rng.shuffle(indices[:32])
            for j in indices:
                r = refs[j]
                pair = dict(
                    target_key=t["utterance_key"],
                    reference_key=r["utterance_key"],
                    protocol="s2",
                    ref_regime=chosen,
                    cosine=float(a[k, j]),
                    wavlm_cosine=float(b[k, j]),
                )
                try:
                    validate(t, r, pair)
                except ValueError:
                    continue
                pairs.append(pair)
                used[j] = True
                remaining[chosen][slot] -= 1
                break
        if not any(map(sum, remaining.values())):
            break
    if any(map(sum, remaining.values())):
        raise ValueError(remaining)
    return pairs


def describe(pairs, rows, edges):
    def stats(sub):
        ts = [rows[p["target_key"]] for p in sub]
        rs = [rows[p["reference_key"]] for p in sub]
        return dict(
            n=len(sub),
            target_videos=len({t["video_id"] for t in ts}),
            ref_videos=len({r["video_id"] for r in rs}),
            target_100ms=sum(min(edges[t["utterance_key"]][:2]) >= 100 for t in ts),
            ref_100ms=sum(min(edges[r["utterance_key"]][:2]) >= 100 for r in rs),
            ref_min=min(r["duration_seconds"] for r in rs),
            ref_max=max(r["duration_seconds"] for r in rs),
            max_seconds=max(t["duration_seconds"] + r["duration_seconds"] for t, r in zip(ts, rs)),
            max_share=max(b / (a + b) for t, r in zip(ts, rs) for a, b in zip(clocks(t, True), clocks(r, False))),
            max_cam=max(p["cosine"] for p in sub),
            max_wavlm=max(p["wavlm_cosine"] for p in sub),
        )

    return {"all": stats(pairs), **{reg: stats([p for p in pairs if p["ref_regime"] == reg]) for reg in SETTINGS}}


def main():
    rows = source(ROOT)
    edges = margins()
    if any(edges[k][2] != r["original_num_samples"] for k, r in rows.items()):
        raise ValueError("Audio durations changed")
    summary = {"seed": 666, "manifest": TRAIN_SHA, "padding": False}
    for split in QUOTAS:
        pairs = pair_split(rows, edges, split)
        publish(OUT / f"{split}.jsonl", "".join(json.dumps(p, sort_keys=True) + "\n" for p in pairs).encode())
        summary[split] = describe(pairs, rows, edges)
        print(split, summary[split], flush=True)
    names = [
        "source_edges.json",
        "wavlm/bank_0.npz",
        "wavlm/bank_1.npz",
        "cross_equal/train.jsonl",
        "cross_equal/dev.jsonl",
    ]
    summary["files"] = {name: sha(CACHE / name) for name in names}
    publish(OUT / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    train, dev, digest = read_equal(ROOT, CACHE)
    seen = set()
    for batch in itertools.islice(balanced_batches(train, 666), 1000):
        if len(batch) != 8 or sum(r["ref_regime"] == "short" for r in batch) != 4:
            raise ValueError("Unbalanced training batch")
        seen.update(p["target_key"] for p in batch)
    if len(seen) != 8000 or len(dev) != 256:
        raise ValueError("Unexpected target reuse")
    print("Verified 1000 batches and both dev groups", digest, flush=True)


if __name__ == "__main__":
    main()

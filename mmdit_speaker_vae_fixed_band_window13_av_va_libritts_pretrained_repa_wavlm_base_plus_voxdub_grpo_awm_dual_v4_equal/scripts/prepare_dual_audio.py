"""Keep the full utterance. Only crop surplus low-energy edges from train and val WAVs."""

import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from omegaconf import OmegaConf

from aligndit.rl.cross_speaker import _atomic, _within
from aligndit.rl.experiment_data import _read_manifests, seed_for

PROJECT = Path(__file__).resolve().parents[1]
CACHE = PROJECT / "runs/grpo_awm/cache_dual_v4"
SHORT = CACHE / "short"
DS = OmegaConf.load(PROJECT / "src/aligndit/config/finetune_voxdub_repa.yaml").datasets
DATASET = Path(DS.cache_root).parents[1]


def publish(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to replace {path}")
    else:
        _atomic(path, raw)


def edges(pcm):
    # Same non-overlapping 10 ms energy windows as CrossDub v4.
    x = pcm.astype("float32") / 32768
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    energy = 10 * np.log10(1e-10 + (frames * frames).mean(1))
    low = energy < np.quantile(energy, 0.75) - 18
    return int(low.argmin()) * 10, int(low[::-1].argmin()) * 10


def inspect(row):
    key = row["utterance_key"]
    raw = (DATASET / row["media_audio"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["audio_sha256"]:
        raise ValueError(key)
    pcm, rate = sf.read(io.BytesIO(raw), dtype="int16")
    n = len(pcm)
    if rate != 16000 or pcm.shape != (row["num_samples"],) or sf.info(io.BytesIO(raw)).subtype != "PCM_16":
        raise ValueError(key)
    h, t = edges(pcm)
    result = (key, [h, t, n])
    if n > 48000 or min(h, t) < 100:
        return (*result, None)
    # Do not remove any sample between the first and last active windows.
    # Even the trailing incomplete window is excluded from the removable budget.
    left, right = (h - 100) * 16, (t - 100) * 16
    minimum = max(160, (n - left - right + 159) // 160)
    if minimum > 200:
        return (*result, None)
    preferred = 160 + seed_for(666, "ref-ms", key) % 26
    for ticks in range(max(minimum, preferred), 201):
        size = ticks * 160
        start = min(left, max(n - size - right, (n - size) // 2))
        end = start + size
        if not (0 <= start <= left and 0 <= n - end <= right):
            raise ValueError(key)
        clip = pcm[start:end]
        head, tail = edges(clip)
        if min(head, tail) < 100:
            continue
        new_key = f"{key}_R{start}_{end}"
        wav = SHORT / "audio" / (new_key + ".wav")
        data = io.BytesIO()
        sf.write(data, clip, 16000, format="WAV", subtype="PCM_16")
        publish(wav, data.getvalue())
        if not np.array_equal(sf.read(wav, dtype="int16")[0], clip):
            raise ValueError(wav)
        ref = dict(
            utterance_key=new_key,
            split=row["split"],
            video_id=row["video_id"],
            text=row["text"],
            text_norm=row["text_norm"],
            media_audio=str(wav),
            audio_relative_path=new_key + ".wav",
            audio_sha256=hashlib.sha256(data.getvalue()).hexdigest(),
            latent_relative_path=str(SHORT / "latents" / (new_key + ".npy")),
            num_samples=size,
            latent_frames=(size + 399) // 400,
            mouth_frames=(size + 639) // 640,
            parent_key=key,
            parent_sha256=row["audio_sha256"],
            start_sample=start,
            end_sample=end,
            head_ms=head,
            tail_ms=tail,
        )
        return (*result, ref)
    return (*result, None)


def main():
    records, _ = _read_manifests(DS)
    selected = [r for r in records.values() if _within(r, 2, 3) or _within(r, 5, 9)]
    selected.sort(key=lambda r: r["num_samples"])
    edges_by_key, references = {}, []
    with ThreadPoolExecutor(12) as pool:
        for i, (key, meta, ref) in enumerate(pool.map(inspect, selected), 1):
            if ref:
                references.append(ref)
            edges_by_key[key] = meta
            if i % 4000 == 0:
                print("scanned", i, "references", len(references), flush=True)
    publish(SHORT / "refs.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in references).encode())
    publish(CACHE / "source_edges.json", json.dumps(edges_by_key, sort_keys=True).encode())
    for split in ("train", "val"):
        refs = [r for r in references if r["split"] == split]
        print(
            split,
            len(refs),
            len(set(r["video_id"] for r in refs)),
            np.quantile([r["num_samples"] / 16000 for r in refs], [0, 0.25, 0.5, 0.75, 1]),
            Counter(
                n // 16000
                for k, (h, t, n) in edges_by_key.items()
                if k.startswith(split + "/") and n >= 80000 and min(h, t) >= 100
            ),
        )


if __name__ == "__main__":
    main()

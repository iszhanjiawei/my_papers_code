"""Build SpeakerVid targets, aligned voice embeddings, and unpadded visual features.

Source scripts/dual_v4_env.sh first. Input clips are read-only, original annotated
SpeakerVid targets that passed the production single-face and audio validators.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf


PROD = Path("/zjw524/datasets/CrossDub-Bench/production")
ROOT = Path("/zjw524/datasets/speakervid_grpo_v1")
MAN = ROOT / "manifests"


def atomic(path, func):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as out:
        func(out)
    tmp.replace(path)


def checked(path, expected):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return raw


def load(path, excluded):
    k = path.stem
    a = json.loads(path.read_bytes())
    if a.get("source") != "SpeakerVid-5M" or a["video_id"] in excluded or not a.get("eligible"):
        return "source, holdout or audio eligibility"
    n = a["num_samples"]
    frames = a["frames_25hz"]
    if not 80000 <= n <= 144000 or not 125 <= frames <= 225:
        return "duration"
    face = PROD / "visual/status" / path.name
    if not face.is_file():
        return "missing visual status"
    v = json.loads(face.read_bytes())
    if v["status"] != "pass" or not v["face"]["single_face_verified"]:
        return "visual quality"
    m = json.loads((PROD / "media/target" / path.name).read_bytes())
    vid = a["video_id"]
    if not (a["clip_key"] == v["clip_key"] == m["clip_key"] == k
            and vid == v["video_id"] == m["video_id"]
            and m["source"] == a["source"] and m["channel_id"] == a["channel_id"]
            and m["sha256"] == a["media_sha256"] == v["video_sha256"]
            and a["audio_sha256"] == v["audio_sha256"]
            and Path(v["video_path"]).stat().st_size > 0):
        raise ValueError(f"Inconsistent source for {k}")
    if not (a["audio_ok"] and m["text"].strip() and a["text"] == m["text"]
            and v["frames"] == m["frames"] == frames == v["mouth_frames"]
            and v["fps"] == m["fps"] == 25
            and v["num_samples"] == n == frames * 640 and a["sample_rate"] == 16000):
        return "text or frame alignment"
    wav = checked(a["wav_path"], a["audio_sha256"])
    checked(v["mouth_path"], v["mouth_sha256"])
    x, rate = sf.read(io.BytesIO(wav), dtype="float32")
    if rate != 16000 or x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected audio for {k}")
    energy = 10 * np.log10(1e-10 + np.square(x.reshape(-1, 160)).mean(axis=1))
    low = energy < np.quantile(energy, 0.75) - 18
    with np.load(io.BytesIO(checked(a["npz_path"], a["npz_sha256"])), allow_pickle=False) as data:
        camp, wavlm = (data[key].astype("float32") for key in ("camp", "wavlm"))
    for vec, size in [(camp, 192), (wavlm, 256)]:
        if vec.shape != (size,) or not np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4):
            raise ValueError(f"Invalid speaker vector for {k}")
    row = dict(key=f"speakervid/train/{vid}/{k}", video_id=vid, channel_id=a["channel_id"],
               text=m["text"], num_samples=n, frames=frames, audio=a["wav_path"],
               mouth_video=v["mouth_path"], video_40hz=str(ROOT / "video_40hz" / vid / (k + ".npy")),
               source_key=k, head_ms=int(low.argmin()) * 10, tail_ms=int(low[::-1].argmin()) * 10,
               audio_sha256=a["audio_sha256"], mouth_sha256=v["mouth_sha256"], wer=a["wer"])
    return row, camp, wavlm


def validate(r):
    x = np.load(r["video_40hz"], allow_pickle=False)
    expected = ((r["num_samples"] + 399) // 400, 1024)
    if x.dtype != np.float32 or x.shape != expected or not np.isfinite(x).all():
        raise ValueError(f"Invalid visual feature for {r['key']}")
    return x.shape[0]


def main():
    start = time.monotonic()
    exclude = MAN / "excluded_ids.txt"
    excluded = set(exclude.read_text().split())
    if not excluded:
        raise ValueError("Empty exclusion list")
    print("Excluded IDs", len(excluded))
    raw = sorted((PROD / "audio/target").glob("*.json"))
    with ThreadPoolExecutor(12) as pool:
        items = list(pool.map(lambda p: load(p, excluded), raw))
    print("Skipped", Counter(i for i in items if isinstance(i, str)))
    rows, camp, wavlm = zip(*(i for i in items if isinstance(i, tuple)))
    if len(set(r["key"] for r in rows)) != len(rows) or {r["video_id"] for r in rows} & excluded:
        raise ValueError("Repeated or excluded target")
    meta = dict(count=len(rows), videos=len(set(r["video_id"] for r in rows)),
                channels=len(set(r["channel_id"] for r in rows)),
                natural100=sum(min(r["head_ms"], r["tail_ms"]) >= 100 for r in rows))
    print("Selected", meta)
    npz, manifest = MAN / "targets.npz", MAN / "targets.jsonl"
    previous = {}
    if manifest.exists():
        previous = {r["key"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    atomic(npz, lambda f: np.savez(f, camp=np.stack(camp), wavlm=np.stack(wavlm)))
    atomic(manifest, lambda f: f.write(lines))
    print("Published", manifest, npz, f"after {time.monotonic() - start:.1f}s")
    todo = sorted((r for r in rows if previous.get(r["key"]) != r or not Path(r["video_40hz"]).is_file()),
                  key=lambda r: r["frames"])
    if todo:
        from voxdub_prep import visual
        extract = visual.build()
        for i in range(0, len(todo), 64):
            batch = [dict(r, mouth_path=r["mouth_video"], mouth_frames=r["frames"],
                          latent_frames=(r["num_samples"] + 399) // 400) for r in todo[i:i+64]]
            for r, x in zip(batch, extract(batch), strict=True):
                atomic(Path(r["video_40hz"]), lambda f: np.save(f, x, allow_pickle=False))
            print(f"AV-HuBERT {i + len(batch)}/{len(todo)} after {time.monotonic() - start:.1f}s")
    with ThreadPoolExecutor(8) as pool:
        meta["latent_frames"] = sum(pool.map(validate, rows))
    with np.load(npz, allow_pickle=False) as d:
        for name, data in (("camp", camp), ("wavlm", wavlm)):
            np.testing.assert_array_equal(d[name], np.stack(data))
    if manifest.read_bytes() != lines or set(exclude.read_text().split()) != excluded:
        raise ValueError("Target or exclusion list changed during extraction")
    for path in (exclude, npz, manifest):
        meta[path.name] = sha256(path.read_bytes()).hexdigest()
    atomic(MAN / "targets.verified.json", lambda f: f.write((json.dumps(meta, indent=2) + "\n").encode()))
    print("Verified", meta, f"after {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()

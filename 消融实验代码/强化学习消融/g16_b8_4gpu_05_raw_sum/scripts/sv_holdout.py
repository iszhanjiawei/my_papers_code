"""Assemble ordered, unit-length speaker vectors for three v4 test sets.

Run after sourcing scripts/dual_v4_env.sh with a single visible GPU.
"""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from aligndit.rl.cross_speaker import _atomic, _extract, _speaker


DATA = Path("/zjw524/datasets")
OUT = DATA / "speakervid_grpo_v1/manifests"
CROSS = DATA / "CrossDub-Bench/v4_margin100/work/listening_1000"
CELEB = DATA / "CelebV-Dub/test_sets/v4"
VOX = DATA / "voxdub_80h/test_sets/v4"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def voxdub():
    pairs = read(VOX / "setting2/evaluation.jsonl")
    hashes = {r["id"]: r["speaker_embedding"] for r in read(VOX / "features.sha256.jsonl")}
    rows = []
    for role in ("target", "reference"):
        for pair in pairs:
            key = pair["id" if role == "target" else "reference_id"]
            audio = pair[role + "_audio"]
            camp = Path(audio.replace("/audio/", "/camp/")).with_suffix(".npy")
            if role == "reference" and str(camp) != pair["reference_speaker_embedding"]:
                raise ValueError(f"Inconsistent reference embedding for {key}")
            if not audio.endswith("/" + key + ".wav"):
                raise ValueError(f"Audio key mismatch for {key}")
            rows.append(dict(role=role, utterance_key=key, media_audio=audio,
                             audio_sha256=pair[role + "_audio_sha256"], camp_path=camp,
                             num_samples=pair[role + "_samples_16khz"]))
    keys = [r["utterance_key"] for r in rows]
    if len(rows) != 400 or len(set(keys)) != 400 or set(keys) != set(hashes):
        raise ValueError("VoxDub v4 key coverage mismatch")

    def load_camp(row):
        raw = row["camp_path"].read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[row["utterance_key"]]:
            raise ValueError(f"CAM++ checksum mismatch for {row['utterance_key']}")
        return np.load(io.BytesIO(raw), allow_pickle=False)

    with ThreadPoolExecutor(12) as pool:
        camp = np.stack(list(pool.map(load_camp, rows)))
    print("VoxDub CAM++ validated", camp.shape)
    dest = OUT / "holdout_vox_wavlm.npz"
    device = torch.device("cuda:0")
    _extract(rows, Path("/"), dest, _speaker(device), device)
    with np.load(dest, allow_pickle=False) as z:
        index = {key: i for i, key in enumerate(z["keys"].tolist())}
        if set(keys) != set(index):
            raise ValueError("Incomplete or inconsistent VoxDub WavLM keys")
        wavlm = z["vectors"][[index[k] for k in keys]]
    return [r["role"] + "/" + r["utterance_key"] for r in rows], camp, wavlm


def main():
    keys, camp, wavlm = [], [], []

    def add(source, expected, ids, a, b):
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(f"Invalid keys for {source}")
        for vec, dst, dim in [(a, camp, 192), (b, wavlm, 256)]:
            vec = vec.astype(np.float64)
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            if vec.shape != (expected, dim) or not np.isfinite(vec).all() or np.any(norm < 1e-8):
                raise ValueError(f"Invalid vectors for {source}")
            dst.append((vec / norm).astype(np.float32))
        keys.extend(source + "/" + key for key in ids)
        print(source, expected, "cumulative", len(keys))

    for role, count in (("target", 1000), ("reference", 586)):
        with np.load(CROSS / (role + "_voices.npz"), allow_pickle=False) as z:
            add("crossdub/" + role, count, z["keys"], z["camp"], z["wavlm"])
    with np.load(CELEB / "speaker_audit.npz", allow_pickle=False) as z:
        for role in ("target", "reference"):
            add("celebvdub/" + role, 213, z[role + "_id"], z[role + "_camp"], z[role + "_wavlm"])
    add("voxdub", 400, *voxdub())
    arrays = dict(keys=np.array(keys), camp=np.concatenate(camp), wavlm=np.concatenate(wavlm))
    if len(keys) != 2412 or len(set(keys)) != len(keys):
        raise ValueError("Incorrect overall speaker set size")
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    dest = OUT / "holdout.npz"
    _atomic(dest, buf.getvalue())
    with np.load(dest, allow_pickle=False) as table:
        for key, arr in arrays.items():
            np.testing.assert_array_equal(table[key], arr)
    print("Verified", dest, {k: a.shape for k, a in arrays.items()},
          hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

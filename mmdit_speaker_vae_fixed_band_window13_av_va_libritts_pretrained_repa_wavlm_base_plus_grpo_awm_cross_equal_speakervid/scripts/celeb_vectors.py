"""Exact-length CelebV-Dub WavLM speaker screening, without audio padding or cropping."""

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data")
CACHE = Path(__file__).resolve().parents[1] / "runs/grpo_awm/cache"
MANIFEST = ROOT / "CelebVDub_svae1000k_sample_seed666_fp32/manifests/train.jsonl"
TRAIN_SHA = "0d16d5c8f00eb25ee51c7de604299a37cace1bc0e65b7127a45420c433b4d395"
WAVLM = {
    "wavlm_large_finetune.pth": "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    "wavlm_large_s3prl.pt": "e571ada7ad695d0e9d58a221061ac49574da2af8803d83823ebe5ad72f87b139",
}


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


def waveform(row):
    x, rate = sf.read(ROOT / "CelebVDub/audio" / row["audio_relative_path"], dtype="float32")
    if rate != 16000 or x.shape != (row["original_num_samples"],) or not np.isfinite(x).all():
        raise ValueError(row["utterance_key"])
    return x


@torch.inference_mode()
def extract(rank):
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("Unexpected source manifest")
    rows = [
        r
        for r in map(json.loads, raw.splitlines())
        if 25600 <= r["original_num_samples"] <= 48000 or 80000 <= r["original_num_samples"] <= 144000
    ]
    rows.sort(key=lambda r: (r["original_num_samples"], r["utterance_key"]))
    dest = CACHE / "wavlm"
    path = dest / f"bank_{rank}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as frozen:
            vectors = frozen["vectors"]
            if (
                str(frozen["manifest"]) != TRAIN_SHA
                or json.loads(str(frozen["weights"])) != WAVLM
                or frozen["keys"].tolist() != [r["utterance_key"] for r in rows[rank::2]]
                or vectors.shape != (len(rows[rank::2]), 256)
                or not np.isfinite(vectors).all()
                or np.any(np.linalg.norm(vectors, axis=1) == 0)
            ):
                raise ValueError(f"Incompatible speaker bank {path}")
        receipt = CACHE / "cross_equal/summary.json"
        if receipt.exists():
            expected = json.loads(receipt.read_bytes())["files"][path.relative_to(CACHE).as_posix()]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen speaker bank changed: {path}")
        print("Verified existing WavLM features", rank, len(vectors))
        return
    groups = {}
    for row in rows[rank::2]:
        groups.setdefault(row["original_num_samples"], []).append(row)
    batches = [g[i : i + 16] for g in groups.values() for i in range(0, len(g), 16)]
    device = torch.device("cuda:0")
    model = _speaker(device)
    dest.mkdir(exist_ok=True, parents=True)

    def load_batch(batch):
        return np.stack([waveform(r) for r in batch])

    total = 0
    all_vectors, all_names = [], []
    with ThreadPoolExecutor(8) as pool:
        jobs = {}
        for i, batch in enumerate(batches):
            for j in range(i, min(len(batches), i + 12)):
                if j not in jobs:
                    jobs[j] = pool.submit(load_batch, batches[j])
            waves = jobs.pop(i).result()
            names = [r["utterance_key"] for r in batch]
            vectors = model(torch.from_numpy(waves).to(device)).cpu().float().numpy()
            if (
                vectors.shape != (len(names), 256)
                or not np.isfinite(vectors).all()
                or np.any(np.linalg.norm(vectors, axis=1) == 0)
            ):
                raise ValueError(names)
            if i == 0:
                # Check batched feature extraction against the single-WAV reward path.
                a = model(torch.from_numpy(waves[:1]).to(device)).cpu().numpy()[0]
                similarity = np.dot(a, vectors[0]) / (np.linalg.norm(a) * np.linalg.norm(vectors[0]))
                if not similarity > 0.9999:
                    raise ValueError(similarity)
                print("single/batch cosine", similarity, flush=True)
            all_names.extend(names)
            all_vectors.append(vectors)
            total += len(batch)
            if i % 50 == 0 or i + 1 == len(batches):
                print("rank", rank, total, "/", len(rows[rank::2]), flush=True)
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
        np.savez(
            f,
            keys=all_names,
            vectors=np.concatenate(all_vectors),
            manifest=TRAIN_SHA,
            weights=json.dumps(WAVLM, sort_keys=True),
        )
    Path(f.name).replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int, choices=(0, 1))
    extract(parser.parse_args().rank)

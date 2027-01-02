"""Extract five DINOv2-S/14 full-frame features per clip for the paper test sets."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Model

from manifests import DATA, OUT, ROOT, load_rows, sha

FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
MODEL_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


def sample(row):
    video = cv2.VideoCapture(row["video"], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or n != row["num_frames"] or n < 5:
            raise ValueError((row["id"], n, row["num_frames"]))
        indices = [round((n - 1) * x) for x in FRACTIONS]
        images = []
        for idx in range(indices[-1] + 1):
            if not video.grab():
                raise ValueError((row["id"], idx))
            if idx in indices:
                ok, frame = video.retrieve()
                if not ok:
                    raise ValueError((row["id"], idx))
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                images.append(np.asarray(rgb.resize((224, 224), Image.Resampling.BICUBIC)))
        assert len(images) == 5 and len(set(indices)) == 5
        frames = np.stack(images)
        return frames, indices, hashlib.sha256(frames.tobytes()).hexdigest()
    finally:
        video.release()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--weights", type=Path, default=ROOT / "cache/huggingface/crossdub_eval/dinov2-small"
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out / "features"
    out.mkdir(exist_ok=True, parents=True)
    assert sha(args.weights / "model.safetensors") == MODEL_SHA
    model = (
        Dinov2Model.from_pretrained(args.weights, local_files_only=True).eval().to(args.device)
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device=args.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=args.device).view(1, 3, 1, 1)
    start = time.monotonic()
    for name, (_, _, manifest_sha) in DATA.items():
        rows = load_rows(name)
        features, indices, hashes = [], [], []
        print("Starting", name, len(rows), flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(rows), 40):
                group = rows[first : first + 40]
                decoded = list(pool.map(sample, group))
                for j in range(0, len(decoded), args.batch):
                    batch = decoded[j : j + args.batch]
                    pixels = torch.from_numpy(np.stack([a[0] for a in batch])).to(args.device)
                    x = pixels.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float()
                    feat = model(pixel_values=(x / 255.0 - mean) / std).last_hidden_state[:, 0]
                    features.append(feat.cpu().numpy().reshape(-1, 5, 384))
                    indices.extend(a[1] for a in batch)
                    hashes.extend(a[2] for a in batch)
                print(
                    name,
                    first + len(group),
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
        all_features = np.concatenate(features)
        assert all_features.shape == (len(rows), 5, 384) and np.isfinite(all_features).all()
        np.savez(
            out / (name + ".npz"),
            ids=[r["id"] for r in rows],
            features=all_features,
            frame_indices=indices,
            frames_sha256=hashes,
            weights_sha256=MODEL_SHA,
            manifest_sha256=manifest_sha,
            fractions=FRACTIONS,
        )
    print("Complete", flush=True)


if __name__ == "__main__":
    main()

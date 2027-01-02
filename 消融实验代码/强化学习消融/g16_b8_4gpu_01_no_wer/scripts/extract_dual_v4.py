"""Extract train/val short-reference features. Each stage uses visible cuda:0."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib
from importlib.util import find_spec, module_from_spec
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = next(p.parent for p in PROJECT.parents if p.name == "my_papers_code")
ROOT = PROJECT / "runs/grpo_awm/cache_dual_v4/short"
MANIFEST = ROOT / "refs.jsonl"
sys.path[:0] = [str(PROJECT / "src"), str(WORKSPACE / "voxdub_prep"), str(WORKSPACE)]

from voxdub_prep.common import DIR, jsonfile, lines, sha
from voxdub_prep.svae import read_pcm
from voxdub_prep.worker import extract_safe, partition, publish, validate


def read_reference(row):
    key = row["utterance_key"]
    parts = key.split("/")
    if (
        len(parts) != 3
        or parts[0] != row["split"]
        or parts[0] not in ("train", "val")
        or any(p in ("", ".", "..") for p in parts)
    ):
        raise ValueError(f"Invalid train/val reference key: {key}")
    path = Path(row["media_audio"])
    n = row["num_samples"]
    if not path.is_absolute() or sha(path) != row["audio_sha256"]:
        raise ValueError(f"Invalid or changed reference WAV: {path}")
    if n <= 0 or (n + 399) // 400 != row["latent_frames"] or not np.any(read_pcm(path, n)):
        raise ValueError(f"Invalid PCM or latent length: {key}")
    return dict(row, key=key, audio_path=str(path))


def extract_speaker_bank(rows):
    from aligndit.rl import cross_speaker as cs

    dest = ROOT / "wavlm.npz"
    if not dest.exists():
        device = "cuda:0"
        cs._extract(rows, ROOT, dest, cs._speaker(device), device)
    # Speaker bank order follows exact WAV lengths in cross_speaker._extract.
    with np.load(dest, allow_pickle=False) as bank:
        expected = [r["key"] for r in sorted(rows, key=lambda r: r["num_samples"])]
        v = bank["vectors"]
        if (
            bank["keys"].tolist() != expected
            or json.loads(bank["model"].item()) != cs.WAVLM
            or v.shape != (len(rows), 256)
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or np.any(np.linalg.norm(v, axis=1) == 0)
        ):
            raise ValueError(f"Invalid WavLM bank: {dest}")
    return {dest.name: sha(dest)}


def extract_arrays(kind, rows):
    def path(row):
        return ROOT / DIR[kind] / (row["key"] + ".npy")

    model = None
    done = 0
    batch_size = 12 if kind == "svae" else 16
    for batch in partition(rows, kind, batch_size, 3600):
        missing = [r for r in batch if not path(r).exists()]
        if missing:
            if model is None:
                if kind == "camp":
                    # Import only CAMPPlus, skipping the FunASR online registry setup.
                    sys.modules["funasr"] = module_from_spec(find_spec("funasr"))
                model = importlib.import_module("voxdub_prep." + kind).build()
            for r, feature in zip(missing, extract_safe(model, missing), strict=True):
                publish(kind, r, feature, ROOT)
        done += len(batch)
        if done == len(rows) or done // 200 != (done - len(batch)) // 200:
            print(f"{kind} {done}/{len(rows)}", flush=True)

    def check(row):
        dest = path(row)
        validate(kind, row, np.load(dest, allow_pickle=False))
        return str(dest.relative_to(ROOT)), sha(dest)

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(check, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("svae", "camp", "wavlm"))
    kind = parser.parse_args().kind
    with (ROOT / f".{kind}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = sha(MANIFEST)
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(read_reference, lines(MANIFEST)))
        if not rows or len({r["key"] for r in rows}) != len(rows):
            raise ValueError("Empty or duplicate short references")
        print(f"{kind} verified {len(rows)} WAVs, refs.jsonl sha256={digest}", flush=True)
        stamp = ROOT / f"{kind}.inputs.json"
        if stamp.exists() and json.loads(stamp.read_bytes())["refs_sha256"] != digest:
            raise ValueError(f"Changed reference manifest since {kind} extraction")
        jsonfile(stamp, {"refs_sha256": digest})
        outputs = extract_speaker_bank(rows) if kind == "wavlm" else extract_arrays(kind, rows)
        if sha(MANIFEST) != digest:
            raise ValueError("Reference manifest changed during extraction")
        result = {"refs_sha256": digest, "references": len(rows), "outputs": outputs}
        receipt = ROOT / f"{kind}.verified.json"
        if receipt.exists() and json.loads(receipt.read_bytes()) != result:
            raise ValueError(f"Changed {kind} features since previous verification")
        jsonfile(receipt, result)
        print(f"{kind} verified {len(rows)} references in {receipt}", flush=True)


if __name__ == "__main__":
    main()

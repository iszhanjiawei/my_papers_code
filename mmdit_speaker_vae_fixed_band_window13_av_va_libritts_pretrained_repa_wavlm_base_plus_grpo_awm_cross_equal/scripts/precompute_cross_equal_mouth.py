"""Preflight CelebV-Dub mouth crops in the order of a frozen cross-equal run.

Use the normal training cache and its per-clip lock. If a fast pass loses the
face, retry with fresh face boxes and landmarks for every original video frame.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import torch

from aligndit.rl.cross_equal import balanced_batches
from aligndit.rl.mouths import ensure_mouth
from aligndit.script.misc import crop_mouth_celebvdub as crop


def training_batches(run, config):
    batch_size = config["batch_conditions"]
    if config.get("speakervid"):
        with (run / "mixed_train.jsonl").open() as stream:
            pairs = [json.loads(line) for line in stream]
        if len(pairs) != config["steps"] * batch_size:
            raise ValueError("Incomplete SpeakerVid training schedule")
        return (pairs[i:i + batch_size] for i in range(0, len(pairs), batch_size))
    manifest = Path(config["cache_root"]) / "cross_equal/train.jsonl"
    with manifest.open() as stream:
        pairs = [json.loads(line) for line in stream]
    return balanced_batches(pairs, config["seed"])


def prepare(data, cache, key):
    try:
        return ensure_mouth(data, cache, key), False
    except ValueError as exc:
        if not str(exc).startswith(("Unusable mouth landmarks", "No usable facial landmarks", "Mouth crop lies outside")):
            raise
        print(f"{key} retrying with per-frame detection after {exc}", flush=True)
    # This CLI processes clips serially in its own process. Keep the default
    # stride for all other clips, including after a failed dense pass.
    previous = crop.REDETECT_INTERVAL, crop.DETECT_STRIDE
    try:
        crop.REDETECT_INTERVAL = crop.DETECT_STRIDE = 1
        return ensure_mouth(data, cache, key), True
    finally:
        crop.REDETECT_INTERVAL, crop.DETECT_STRIDE = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--start", type=int, required=True, help="First RL step to check, inclusive")
    parser.add_argument("--stop", type=int, help="Last RL step to check, inclusive")
    args = parser.parse_args()
    config = json.loads((args.run / "run_config.json").read_text())
    stop = config["steps"] if args.stop is None else args.stop
    if not config["cross_equal"] or not 1 <= args.start <= stop <= config["steps"]:
        parser.error("Expected a valid step interval for a cross-equal run")
    torch.set_float32_matmul_precision("high")
    data, cache = Path(config["data_root"]), Path(config["cache_root"])
    batches = itertools.islice(training_batches(args.run, config), args.start - 1, stop)
    total = failed = dense = 0
    for step, batch in enumerate(batches, args.start):
        for pair in batch:
            key = pair["target_key"]
            if not key.startswith("celebvdub/"):
                continue
            total += 1
            try:
                path, retried = prepare(data, cache, key)
                dense += int(retried)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                print(f"verified {step} {key} {digest} dense_retry={retried}", flush=True)
            except (ValueError, OSError, RuntimeError) as exc:
                failed += 1
                print(f"failed {step} {key} {exc!r}", flush=True)
    print(f"Checked {total} targets, dense retries succeeded {dense}, failures {failed}", flush=True)
    if failed or not total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

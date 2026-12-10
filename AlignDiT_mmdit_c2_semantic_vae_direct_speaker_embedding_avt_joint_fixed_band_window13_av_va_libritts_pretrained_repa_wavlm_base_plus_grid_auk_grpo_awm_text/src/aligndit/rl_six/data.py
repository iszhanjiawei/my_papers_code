"""Fixed, real-ASR-verified GRID focus conditions and balanced online sampling."""

import csv
import hashlib
import random
from pathlib import Path

from aligndit.rl.experiment_data import seed_for, with_protocol

FOCUS = ("bin", "lay", "red", "place", "green", "white")
MANIFEST_SHA256 = "6b987c55bfc68e54a6757c80f3d268f62b59188337e1c4b442560018c3322e39"
DEFAULT_MANIFEST = (Path(__file__).resolve().parents[3] / "runs" / "grid_focus_review_six"
                    / "mined_six_word_independent_snapshot_3570.tsv")


def read_conditions(path, train):
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The six-word manifest does not match the selected 834-condition snapshot")
    available = {pair["target_key"]: pair for pair in train}
    seen = set()
    pairs = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["target_key"]
            if key in seen or key not in available:
                raise ValueError(f"Duplicate target or target outside training split: {key}")
            pair = with_protocol(available[key], row["protocol"])
            if any(pair[field] != row[field] for field in ("reference_key", "speaker", "target_text")):
                raise ValueError(f"Invalid training reference or text: {key}")
            verified = row["focus_words_checked_on_real"].split(",")
            if (not verified or len(set(verified)) != len(verified)
                    or not set(verified) <= set(FOCUS).intersection(pair["target_text"].split())):
                raise ValueError(f"Invalid verified focus words: {key}")
            seen.add(key)
            pairs.append(dict(pair, focus_words_checked_on_real=verified))
    return pairs


def _protocol_batches(pairs, size, seed):
    if size > len(pairs) or size < 1:
        raise ValueError("Invalid per-protocol batch size")
    ordered = sorted(pairs, key=lambda p: p["target_key"])
    batch = []
    epoch = 0
    while True:
        epoch_rows = ordered.copy()
        random.Random(seed_for(seed, epoch)).shuffle(epoch_rows)
        if batch:
            used = {p["target_key"] for p in batch}
            epoch_rows.sort(key=lambda p: p["target_key"] in used)
        for pair in epoch_rows:
            batch.append(pair)
            if len(batch) == size:
                yield batch
                batch = []
        epoch += 1


def training_batches(pairs, batch_size, same_count, seed):
    streams = [
        _protocol_batches([p for p in pairs if p["protocol"] == name], size, seed_for(seed, name))
        for name, size in (("s1", same_count), ("s2", batch_size - same_count)) if size
    ]
    while True:
        yield [p for stream in streams for p in next(stream)]

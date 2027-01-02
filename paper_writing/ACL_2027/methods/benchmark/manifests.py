"""Frozen inputs for the CrossDub-Bench protocol comparison."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524")
OUT = Path(__file__).resolve().parents[2] / "build" / "benchmark-comparison"
DATA = {
    "CelebV-Dub": (
        "CelebV-Dub/test_sets/v4",
        213,
        "fef1831837e6fe581f244a1022170320650e07ec0c76d15e10f0466ccef97a44",
    ),
    "VoxDub-EN-80h": (
        "voxdub_80h/test_sets/v4",
        200,
        "28a461d88b5634ab3dbdadd16358a22507c8aaaedcc45ea1093def10c277c881",
    ),
    "CrossDub-Bench": (
        "CrossDub-Bench/v4_margin100_listening1000",
        1000,
        "2f17e920a688569625eecd8b27de07542ce4cd76fb35e46fca9cd6d7ae87c382",
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(name, root=ROOT / "datasets"):
    subpath, expected, digest = DATA[name]
    path = root / subpath / "setting2/evaluation.jsonl"
    assert sha(path) == digest, path
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == expected
    assert all(r["video"] != r["mouth_video"] and r["fps"] == 25 for r in rows)
    if os.environ.get("ROOT_PREFIX"):
        for r in rows:
            r["video"] = str(ROOT / Path(r["video"]).relative_to("/zjw524"))
    return rows

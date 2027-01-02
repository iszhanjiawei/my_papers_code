"""Freeze source video exclusions before selecting any SpeakerVid media."""
import json
import os
import re
from pathlib import Path
from hashlib import sha256

root = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524")
data = root / "datasets"
assets = data / "speakervid_grpo_v1/manifests"


def generate():
    excluded = set()
    counts = {}
    for benchmark, size in [("CrossDub-Bench/v4_margin100_listening1000", 1000),
                            ("voxdub_80h/test_sets/v4", 200), ("CelebV-Dub/test_sets/v4", 213)]:
        pairs = list(map(json.loads, (data / benchmark / "setting2/inference.jsonl").read_bytes().splitlines()))
        if len(pairs) != size:
            raise ValueError(benchmark)
        ids = {r[k].split("/")[1] for r in pairs for k in ("id", "reference_id")}
        counts[benchmark] = len(ids)
        excluded |= ids
    test = (data / "SpeakerVid-5M-Dataset/testset.json").read_text()
    excluded.update(re.findall(r"/([\w-]{11})_\d+x\d+_", test))
    for split in ["train", "val", "test"]:
        path = data / "voxdub_80h/features/aligndit_v1/manifests" / f"{split}.jsonl"
        if path.is_file():
            excluded.update(row["video_id"] for row in map(json.loads, path.read_bytes().splitlines()))
    celeb = root / "projects/data/CelebVDub_svae1000k_sample_seed666_fp32/manifests/train.jsonl"
    with celeb.open() as lines:
        excluded.update(row["video_id"] for row in map(json.loads, lines))
    assets.mkdir(exist_ok=True, parents=True)
    out = assets / "excluded_ids.txt"
    raw = ("\n".join(sorted(excluded)) + "\n").encode()
    if out.exists() and out.read_bytes() != raw:
        raise ValueError("Video exclusion set changed")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(out)
    print(counts, len(excluded), sha256(raw).hexdigest())


if __name__ == "__main__":
    generate()

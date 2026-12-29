"""Check the full frozen training input set and both speaker scores before launch."""

import json
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from aligndit.rl.cross_equal import balanced_batches, read_equal, source
from celeb_vectors import CACHE, ROOT
from prepare_cross_equal import features


def check(entry):
    t, r = entry
    data = ROOT / "CelebVDub"
    for row in entry:
        if not (data / "audio" / row["audio_relative_path"]).is_file():
            raise FileNotFoundError(row["utterance_key"])
    if not (data / "video" / Path(t["video_relative_path"]).with_suffix(".mp4")).is_file():
        raise FileNotFoundError(t["utterance_key"])
    for path, shape in [
        (ROOT / "CelebVDub_svae1000k_sample_seed666_fp32" / r["latent_relative_path"], (r["latent_frames"], 64)),
        (data / "avhubert_video_feat" / t["video_relative_path"], (t["video_frames_25hz"], 1024)),
    ]:
        array = np.load(path, allow_pickle=False)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError((path, shape, array.shape))


def main():
    train, dev, digest = read_equal(ROOT, CACHE)
    rows = source(ROOT)
    utterances = lambda split: {p[k] for p in split for k in ("target_key", "reference_key")}
    train_vids = {rows[k]["video_id"] for k in utterances(train)}
    dev_vids = {rows[k]["video_id"] for k in utterances(dev)}
    if train_vids & dev_vids:
        raise ValueError("Training and validation video overlap")
    ordered = list(itertools.islice(balanced_batches(train, 666), 1000))
    flat = [p for batch in ordered for p in batch]
    if (
        len({p["target_key"] for p in flat}) != 8000
        or len({p["reference_key"] for p in flat}) != 8000
        or any(len(batch) != 8 or sum(p["ref_regime"] == "short" for p in batch) != 4 for batch in ordered)
    ):
        raise ValueError("Invalid sampling schedule")
    pairs = flat + dev
    targets = [rows[p["target_key"]] for p in pairs]
    refs = [rows[p["reference_key"]] for p in pairs]
    n = len(pairs)
    for name, array in zip(("cosine", "wavlm_cosine"), features(targets + refs)):
        sim = (array[:n] * array[n:]).sum(1)
        if not np.allclose(sim, [p[name] for p in pairs], atol=2e-6) or sim.max() > 0.15:
            raise ValueError(name)
        print(name, "verified", n, "maximum", float(sim.max()))
    with ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(check, zip(targets, refs)), 1):
            if i % 1000 == 0:
                print("media", i, "/", n, flush=True)
    summary = dict(
        protocol_sha256=digest,
        train=len(train),
        dev=len(dev),
        steps=len(ordered),
        train_videos=len(train_vids),
        dev_videos=len(dev_vids),
        overlap=0,
        verified_media_pairs=n,
    )
    (CACHE / "cross_equal/input_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()

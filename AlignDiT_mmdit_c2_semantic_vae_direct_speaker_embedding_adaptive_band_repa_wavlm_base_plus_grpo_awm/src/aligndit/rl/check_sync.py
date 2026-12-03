"""Measure joint AV-HuBERT reward sensitivity to controlled shifts of held-out GT speech."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

from aligndit.rl.experiment_data import read_splits, stratified_sample
from aligndit.rl.mouths import ensure_mouth
from aligndit.rl.reward_worker import cached_feature, corpus_path, joint_av_cosine, load_av_reader


def shift_audio(audio, samples):
    """Positive shifts delay speech. Clip off both ends and zero-fill the vacant interval."""
    if samples == 0:
        return audio.copy()
    if abs(samples) >= len(audio):
        raise ValueError("The requested offset exceeds the clip duration")
    shifted = np.zeros_like(audio)
    if samples > 0:
        shifted[samples:] = audio[:-samples]
    else:
        shifted[:samples] = audio[-samples:]
    return shifted


@torch.inference_mode()
def diagnose(args):
    root = args.data_root.resolve()
    cache = args.cache_root or args.output.parent / "cache"
    offsets = sorted(set(args.offsets_ms) | {0})
    max_offset = max(map(abs, offsets))
    if max_offset == 0 or args.clips < 1:
        raise ValueError("Supply at least one nonzero offset and one clip")
    _, dev = read_splits(root)
    # One entry per source video. Require a common central region at every offset.
    by_video = {}
    for pair in dev:
        if pair["seconds"] >= 2 * max_offset / 1000 + 0.8:
            by_video.setdefault(pair["target_key"].split("/")[2], pair)
    selected = stratified_sample(list(by_video.values()), args.clips, args.seed)
    sys.path.insert(0, str(root / "av_hubert/fairseq/fairseq"))
    torch.cuda.set_device(torch.device(args.device))
    reader = load_av_reader(root)
    rows = []
    for pair in selected:
        key = pair["target_key"]
        rel = corpus_path(key)
        ground_truth = root / "CelebVDub/audio" / rel.with_suffix(".wav")
        sample_rate, samples = wavfile.read(ground_truth)
        if sample_rate != 16000 or samples.ndim != 1 or samples.dtype != np.int16:
            raise ValueError(f"Expected the corpus's 16 kHz mono PCM16 target: {ground_truth}")
        mouth = str(ensure_mouth(root, cache, key))
        gt_feature = cached_feature(
            cache / "reward_features_v1/avhubert" / rel.with_suffix(".npy"),
            lambda: reader.get_feats((mouth, str(ground_truth))),
        )
        frame_margin = (max_offset * 25 + 999) // 1000
        if len(gt_feature) <= 2 * frame_margin:
            raise ValueError(f"Insufficient interior features on {key}")
        scores, interior = {}, {}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shifted.wav"
            for offset in offsets:
                wavfile.write(path, sample_rate, shift_audio(samples, round(offset * sample_rate / 1000)))
                feature = reader.get_feats((mouth, str(path))).cpu()
                scores[offset] = joint_av_cosine(gt_feature, feature)
                interior[offset] = joint_av_cosine(gt_feature[frame_margin:-frame_margin],
                                                   feature[frame_margin:-frame_margin])
        row = {"target_key": key, "source_video": rel.parts[1], "audio_samples": len(samples),
               "frames": len(gt_feature), "score": scores, "common_interior_score": interior}
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    summary = {}
    for offset in offsets:
        scores = [r["score"][offset] for r in rows]
        drops = np.array([r["score"][0] - r["score"][offset] for r in rows])
        interior_drops = [r["common_interior_score"][0] - r["common_interior_score"][offset] for r in rows]
        summary[offset] = {"mean_score": float(np.mean(scores)), "mean_paired_drop": float(np.mean(drops)),
                           "median_paired_drop": float(np.median(drops)),
                           "clips_below_aligned": int((drops > 0).sum()),
                           "mean_common_interior_drop": float(np.mean(interior_drops))}
    return {
        "protocol": {"split": "video-disjoint train/dev", "seed": args.seed, "clips": args.clips,
                     "offsets_ms": offsets, "positive_offset": "delay audio with zeros; crop to original length",
                     "samples_per_second": 16000, "frames_per_second": 25,
                     "interior_margin_frames_per_side": frame_margin,
                     "source": "same GT audio and mouth for reference and shifted candidate",
                     "checkpoint": str(root / "large_vox_iter5.pt")},
        "summary": summary, "clips": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/grpo_awm/diagnostics/sync_shift.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--clips", type=int, default=8)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--offsets-ms", type=int, nargs="+", default=[-400, -200, -80, 0, 80, 200, 400])
    args = parser.parse_args()
    report = diagnose(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.replace(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()


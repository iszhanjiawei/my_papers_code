"""Generate a small, deterministic val-only sample of 150k rollouts. No optimizer or test data."""

import argparse
import json
import os
from pathlib import Path

import torch
import torchaudio

from aligndit.rl.awm_model import CHECKPOINT_SHA256, CONFIG_PATH, build_source, load_composed_config
from aligndit.rl.experiment_data import seed_for


def score_probe(args, selected, records, cfg):
    import time
    from collections import Counter
    from types import SimpleNamespace

    from aligndit.rl import ctc_ties
    from aligndit.rl.experiment_data import relative_advantages
    from aligndit.rl.rewards import RewardScorer
    from aligndit.rl.train_awm import atomic_json, matrix, score_candidate

    out = args.output
    root = Path(load_composed_config(CONFIG_PATH).datasets.cache_root).parents[1]
    if json.loads((out / "conditions.json").read_text()) != cfg:
        raise ValueError("Probe inputs changed")
    scorer = RewardScorer(args.data_root, args.cache_root, torch.device("cuda:0"))
    ctc = ctc_ties.FrozenCTC(
        Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/cache/ctc_alignment/facebook_wav2vec2_base_960h"), "cuda:0"
    )
    groups = []
    try:
        for i, pair in enumerate(selected):
            t, r = records[pair["target_key"]], records[pair["reference_key"]]
            condition = SimpleNamespace(
                target_key=t["key"],
                reference_key=r["key"],
                target_audio=root / t["media_audio"],
                reference_audio=root / r["media_audio"],
                mouth=root / t["media_mouth"],
                target_text=t["text"],
            )
            waves = []
            for j in range(cfg["group"]):
                path = out / f"{i:03}_{j}.wav"
                until = time.monotonic() + args.wait
                while not path.exists() and time.monotonic() < until:
                    time.sleep(1)
                wav, sr = torchaudio.load(str(path))
                if sr != 16000 or wav.shape != (1, t["num_samples"]):
                    raise ValueError(path)
                waves.append(wav[0])
            candidates = [
                score_candidate(scorer, condition, wave, j, seed_for(666, "probe", t["key"], j))
                for j, wave in enumerate(waves)
            ]
            group = {"target_key": t["key"], "reference_key": r["key"], "candidates": candidates}
            ctc_ties.score_ties(group, waves, t["text"], ctc)
            # Identical-wave and 0.6 second dropout controls, excluded from all candidate rankings.
            corrupted = waves[0].clone()
            mid = len(corrupted) // 2
            corrupted[mid - 4800 : mid + 4800] = 0
            control = ctc.score([waves[0], waves[0], corrupted], t["text"])
            if control:
                group["duplicate_gap"] = abs(control[0] - control[1])
                group["dropout_penalty"] = control[0] - control[2]
            groups.append(group)
            atomic_json(out / f"scored_{i:03}.json", group)
            print(i + 1, group["ctc_status"], [c["wer"]["edits"] for c in candidates], flush=True)
    finally:
        scorer.close()
    batches = []
    for pos in range(0, len(groups), 8):
        batch = groups[pos : pos + 8]
        before, _, _ = relative_advantages(matrix(batch), [2, 1, 1, 1])
        after, stats = ctc_ties.apply_ties(before, batch)
        for a, b, g in zip(before, after, batch, strict=True):
            g["before"] = a.tolist()
            g["after"] = b.tolist()
        batches.append(stats)
    summary = {
        "counts": dict(Counter(g["ctc_status"] for g in groups)),
        "batches": batches,
        "groups": groups,
        "weight": ctc_ties.DEFAULT_WEIGHT,
        "scale": ctc_ties.DEFAULT_SCALE,
        "threshold": ctc_ties.MIN_SPREAD,
    }
    atomic_json(out / "reward_probe.json", summary)
    print(summary["counts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/grpo_awm/probe_cross_speaker_short"))
    parser.add_argument("--cache-root", type=Path, default=Path("runs/grpo_awm/cache"))
    parser.add_argument(
        "--data-root", type=Path, default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data")
    )
    parser.add_argument("--per-bin", type=int, default=8)
    parser.add_argument("--score", action="store_true", help="Score an existing probe without loading the policy")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for a pending probe WAV")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(666)
    from aligndit.rl.cross_speaker import read_cross_dev

    dev, records = read_cross_dev(load_composed_config(CONFIG_PATH), args.cache_root)
    selected = []
    for low in range(5, 9):
        bucket = [p for p in dev if min(8, int(p["seconds"])) == low]
        if not 0 < args.per_bin <= len(bucket):
            raise ValueError("Infeasible validation quota")
        bucket.sort(key=lambda p: seed_for(666, "probe", p["target_key"]))
        selected.extend(bucket[: args.per_bin])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    path = out / "conditions.json"
    cfg = {"pairs": selected, "checkpoint_sha256": CHECKPOINT_SHA256, "nfe": 32, "seed": 666, "group": 4}
    if args.score:
        score_probe(args, selected, records, cfg)
        return
    source = build_source(args.data_root, torch.device("cuda:0"), records)
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Different probe in this directory")
    path.write_text(json.dumps(cfg, indent=2))
    for i, pair in enumerate(selected):
        cond = source.condition(pair)
        if not all(key.startswith("val/") for key in (cond.target_key, cond.reference_key)):
            raise ValueError("Only validation pairs are permitted")
        for j in range(cfg["group"]):
            dest = out / f"{i:03}_{j}.wav"
            if dest.exists():
                info = torchaudio.info(str(dest))
                if info.num_frames != cond.target_samples or info.sample_rate != 16000:
                    raise ValueError("Invalid previous probe WAV")
                continue
            _, wave = source.rollout(cond, seed_for(666, "probe", cond.target_key, j), cfg["nfe"])
            tmp = dest.with_suffix(".tmp.wav")
            torchaudio.save(str(tmp), wave[None], 16000, encoding="PCM_S", bits_per_sample=16)
            tmp.replace(dest)
        print(f"val rollout {i + 1}/{len(selected)} {cond.target_key}", flush=True)


if __name__ == "__main__":
    main()

"""Screen GRID RL training clips for target-word errors without updating the policy."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path

import jiwer
import torch
import torchaudio

from aligndit.rl.awm_model import BASE_UPDATE, build_source
from aligndit.rl.experiment_data import read_splits, seed_for, with_protocol
from aligndit.rl.rewards import RewardScorer
from aligndit.script.eval.grid_s1_common import normalize_text


FOCUS = {"bin", "red", "lay", "place"}


def mark_slots(truth, slots, result):
    alignment = jiwer.process_words(truth, result["hypothesis"])
    if alignment.substitutions + alignment.deletions + alignment.insertions != result["edits"]:
        raise ValueError("Inconsistent GRID word alignment")
    equal = {i for op in alignment.alignments[0] if op.type == "equal"
             for i in range(op.ref_start_idx, op.ref_end_idx)}
    result["focus_correct"] = {word: i in equal for i, word in slots}
    return result


def screen(source, scorer, pair, candidates, seed):
    truth = normalize_text(pair["target_text"])
    slots = [(i, word) for i, word in enumerate(truth.split()) if word in FOCUS]
    if len({w for _, w in slots}) != len(slots) or not slots:
        raise ValueError(f"Unexpected focus slots: {truth}")
    condition = source.condition(pair)
    wave, rate = torchaudio.load(condition.target_audio)
    if rate != 16000 or wave.shape != (1, condition.target_samples):
        raise ValueError(f"Unexpected real target audio {condition.target_audio}: {wave.shape}, {rate}")
    real = mark_slots(truth, slots, scorer.score(pair, wave[0]))
    verified = [w for _, w in slots if real["focus_correct"][w]]
    generated = []
    if verified:
        for i in range(candidates):
            s = seed_for("grid-focus-mining-v1", seed, pair["protocol"], pair["target_key"], i)
            _, audio = source.rollout(condition, s, nfe=32)
            score = mark_slots(truth, slots, scorer.score(pair, audio))
            generated.append(dict(score, seed=s))
    hard, qualified, always_wrong = [], [], []
    for word in verified:
        right = [c["edits"] for c in generated if c["focus_correct"][word]]
        wrong = [c["edits"] for c in generated if not c["focus_correct"][word]]
        if wrong:
            hard.append(word)
            if not right:
                always_wrong.append(word)
            elif min(right) < max(wrong):
                qualified.append(word)
    status = ("real_asr_unverified" if not verified else "mixed_learnable" if qualified
              else "persistent_error" if always_wrong else "observed_error" if hard else "all_focus_correct")
    return {"target_key": pair["target_key"], "target_text": truth, "protocol": pair["protocol"],
            "reference_key": pair["reference_key"], "speaker": pair["speaker"],
            "focus_slots": {w: i+1 for i, w in slots}, "real": real, "candidates": generated,
            "verified_focus_words": verified, "hard_words": hard, "qualified_focus_words": qualified,
            "always_wrong_focus_words": always_wrong, "status": status}


def validated_pairs(args):
    train, _ = read_splits(args.data_root)
    available = {p["target_key"]: p for p in train}
    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    seen, pairs = set(), []
    for i, r in enumerate(rows):
        k = r["target_key"]
        if k in seen or k not in available:
            raise ValueError(f"Duplicate target or target outside RL train: {k}")
        seen.add(k)
        p = available[k]
        if (p["target_text"] != r["target_text"] or p["speaker"] != r["speaker"]
                or p["reference_key"] != r["s2_reference_key"] or float(r["seconds"]) != p["seconds"]):
            raise ValueError(f"Manifest disagrees with GRID train: {k}")
        if i % args.num_shards == args.shard_index:
            pairs.append(with_protocol(p, r["protocol"]))
    return pairs


def restore_output(file, pairs, candidates):
    """Validate completed rows; discard only an incomplete last append."""
    file.seek(0)
    done = set()
    expected = {p["target_key"]: p for p in pairs}
    while True:
        offset = file.tell()
        line = file.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            file.truncate(offset)
            break
        row = json.loads(line)
        k = row["target_key"]
        if (k in done or k not in expected or row["reference_key"] != expected[k]["reference_key"]
                or row["protocol"] != expected[k]["protocol"]
                or len(row["candidates"]) != (candidates if row["verified_focus_words"] else 0)):
            raise ValueError(f"Invalid saved result {k}")
        done.add(k)
    file.seek(0, os.SEEK_END)
    return done


def run(args):
    pairs = validated_pairs(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ck = args.rl_checkpoint.resolve(strict=True)
    protocol = {"rl_ema": str(ck), "size": ck.stat().st_size, "mtime_ns": ck.stat().st_mtime_ns,
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "shard_index": args.shard_index, "num_shards": args.num_shards, "candidates": args.candidates,
                "seed": args.seed, "nfe": 32, "data_root": str(args.data_root.resolve())}
    metadata = args.output.with_suffix(args.output.suffix + ".config.json")
    with args.output.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if metadata.exists():
            if json.loads(metadata.read_text()) != protocol:
                raise ValueError("Mining configuration differs from existing output")
        elif f.tell():
            raise ValueError("Missing metadata for existing output")
        else:
            tmp = metadata.with_suffix(".tmp")
            tmp.write_text(json.dumps(protocol, indent=2) + "\n")
            os.replace(tmp, metadata)
        done = restore_output(f, pairs, args.candidates)
        selected = pairs[:args.limit]
        jobs = [p for p in selected if p["target_key"] not in done]
        print(f"shard={args.shard_index} selected={len(selected)} pending={len(jobs)}", flush=True)
        if not jobs:
            return
        torch.cuda.set_device(args.policy_device)
        torch.set_float32_matmul_precision("high")
        source = build_source(args.data_root, args.policy_device)
        state = torch.load(ck, mmap=True, map_location="cpu", weights_only=True)
        if state["update"] != BASE_UPDATE + 250:
            raise ValueError(f"Expected RL250 EMA, got {state['update']}")
        ema = {k.removeprefix("ema_model."): v for k, v in state["ema_model_state_dict"].items()
               if k.startswith("ema_model.")}
        source.model.load_state_dict(ema, strict=True)
        source.model.eval().requires_grad_(False)
        del state, ema
        scorer = RewardScorer(args.data_root, None, args.reward_device)
        try:
            with torch.inference_mode():
                for i, p in enumerate(jobs, start=1):
                    row = screen(source, scorer, p, args.candidates, args.seed)
                    f.write((json.dumps(row, allow_nan=False) + "\n").encode())
                    f.flush()
                    if i == 1 or i % 16 == 0 or i == len(jobs):
                        print(f"shard={args.shard_index} processed={i}/{len(jobs)} last={p['target_key']}", flush=True)
        finally:
            scorer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--rl-checkpoint", required=True, type=Path)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--policy-device", type=torch.device, default="cuda:0")
    p.add_argument("--reward-device", type=torch.device, default="cuda:1")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, help="Maximum selected rows in this shard, including completed rows")
    p.add_argument("--candidates", type=int, choices=(2, 4), default=2)
    p.add_argument("--seed", type=int, default=666)
    args = p.parse_args()
    if not 0 <= args.shard_index < args.num_shards or (args.limit is not None and args.limit < 1):
        p.error("Invalid shard or limit")
    run(args)


if __name__ == "__main__":
    main()

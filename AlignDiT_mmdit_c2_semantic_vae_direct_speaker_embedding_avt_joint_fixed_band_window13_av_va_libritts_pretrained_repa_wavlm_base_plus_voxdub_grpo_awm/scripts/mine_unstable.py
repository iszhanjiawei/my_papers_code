"""Screen unseen train pairs with the 150k EMA and the training Whisper scorer.

Use CUDA_VISIBLE_DEVICES to choose one GPU for both networks. Start with
--limit 8 --verify-batch, then drop both flags to resume. Only a complete
summary.json (finished=true) is suitable for building the treatment cache.
"""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from aligndit.rl.cross_speaker import _atomic, adjacent_repeat, validate_cross_pair
from aligndit.rl.experiment_data import SEED, _read_manifests, seed_for


GROUP = 4
NFE = 32


def candidates(pairs, records, history):
    """History determines search order only. All labels require fresh cross-speaker rollouts."""
    priority = set()
    for path in sorted(history.glob("step_*.json")):
        for g in json.loads(path.read_bytes())["groups"]:
            if len({c["wer"]["edits"] for c in g["candidates"]}) > 1:
                priority.add(g["target_key"])
    seen, items = set(), []
    for p in pairs:
        k = p["target_key"]
        t, r = records[k], records[p["reference_key"]]
        if t["split"] != "train" or k in seen:
            raise ValueError(f"Invalid or repeated train target: {k}")
        validate_cross_pair(t, r, p)
        seen.add(k)
        w = t["text_norm"].split()
        if adjacent_repeat(t):
            continue
        repeated_bigram = len(set(itertools.pairwise(w))) < len(w) - 1
        items.append((k not in priority, not repeated_bigram, seed_for(SEED, "mine-order", k), p))
    return [p for *_, p in sorted(items, key=lambda item: item[:3])]


def grade(gt_edits, edits, words):
    if gt_edits:
        return "gt_error"
    if len(edits) != GROUP or words < 1 or min(edits) < 0:
        raise ValueError("Invalid ASR counts")
    lo, hi = min(edits), max(edits)
    if lo == hi:
        return "tie"
    if 2 * hi > words:
        return "outlier"
    if lo == 0:
        return "A" if hi <= 2 else "B"
    return "C" if lo <= 2 and hi * 10 <= 3 * words else "outlier"


@torch.no_grad()
def rollout_group(source, cond, seed, verify=False):
    """Batch identical-length conditions. Draw four independent noises from one isolated RNG stream."""
    device = source.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        # Do not pass seed= to sample: that reseeds each row with the same noise.
        _, trajectory = source.model.sample(
            cond=cond.prompt.expand(GROUP, -1, -1),
            text=cond.tokens.expand(GROUP, -1),
            duration=cond.video.shape[1],
            video=cond.video.expand(GROUP, -1, -1),
            speaker_embedding=cond.speaker.expand(GROUP, -1),
            steps=NFE,
            cfg_strength=5.0,
            cfg_strength_v=2.0,
            sway_sampling_coef=-1.0,
            use_epss=True,
        )
    endpoints = trajectory[-1]
    if endpoints.shape != (GROUP, cond.video.shape[1], cond.prompt.shape[-1]) or not torch.isfinite(endpoints).all():
        raise ValueError(f"Invalid endpoints for {cond.target_key}")
    if any(torch.equal(endpoints[i], endpoints[j]) for i in range(GROUP) for j in range(i)):
        raise ValueError(f"Identical candidate endpoints for {cond.target_key}")
    if verify:
        expected, _ = source.rollout(cond, seed, NFE)
        start = cond.prompt_frames
        actual = endpoints[:1, start : start + cond.target_frames]
        expected = expected[:, start : start + cond.target_frames]
        cos = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item()
        print(f"first batched vs single endpoint cosine={cos:.8f}", flush=True)
        if not cos >= 0.99:
            raise ValueError("Batch/single target trajectories disagree")
    return [source.decode(ep, cond) for ep in endpoints.split(1)]


def screen(source, scorer, p, folder, verify):
    import torchaudio

    from aligndit.rl.reward_worker import CorpusEvaluators

    target = source.records[p["target_key"]]
    path = source.dataset / target["media_audio"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != target["audio_sha256"]:
        raise ValueError(f"Changed GT audio: {path}")

    def transcribe(wav):
        return CorpusEvaluators.transcribe(scorer, wav, target["text"])[1]

    gt = transcribe(path)
    seed = seed_for(SEED, "mine-rollout", p["target_key"], p["reference_key"])
    edits = []
    if gt["edits"] == 0:
        waves = rollout_group(source, source.condition(p), seed, verify)
        wav = folder / "generated.wav"
        for wave in waves:
            if not torch.isfinite(wave).all() or wave.shape != (target["num_samples"],):
                raise ValueError(f"Invalid generated waveform: {p['target_key']}")
            if wave.abs().max().item() < 1e-6:
                edits.append(gt["words"])
                continue
            torchaudio.save(str(wav), wave[None], 16000, encoding="PCM_S", bits_per_sample=16)
            counts = transcribe(wav)
            if counts["words"] != gt["words"]:
                raise ValueError("Inconsistent word count")
            edits.append(counts["edits"])
    return dict(
        p, seed=seed, words=gt["words"], gt_edits=gt["edits"], edits=edits, tier=grade(gt["edits"], edits, gt["words"])
    )


def select(rows, quota, exhausted):
    """Admit tier C only after checking all available targets. Retain one use of each reference."""
    selected = {}
    for tier in "ABC" if exhausted else "AB":
        for row in rows:
            if row["tier"] == tier:
                selected.setdefault(row["reference_key"], row)
                if len(selected) == quota:
                    return list(selected.values())
    return list(selected.values())


def save_status(out, rows, quota, total):
    exhausted = len(rows) == total
    chosen = select(rows, quota, exhausted)
    summary = {
        "pool": total,
        "processed": len(rows),
        "counts": dict(Counter(r["tier"] for r in rows)),
        "quota": quota,
        "selected": len(chosen),
        "selected_counts": dict(Counter(r["tier"] for r in chosen)),
        "shortfall": quota - len(chosen),
        "finished": exhausted or len(chosen) == quota,
    }
    _atomic(out / "selected.jsonl", b"".join((json.dumps(r, allow_nan=False) + "\n").encode() for r in chosen))
    _atomic(out / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary), flush=True)


def resume(path, pairs):
    rows = []
    if path.exists():
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raw = raw[: raw.rfind(b"\n") + 1]
            _atomic(path, raw)
        for line in raw.splitlines():
            row = json.loads(line)
            p = pairs[len(rows)]
            if any(row[k] != v for k, v in p.items()):
                raise ValueError("Changed mining order")
            if row["tier"] != "used_reference" and grade(row["gt_edits"], row["edits"], row["words"]) != row["tier"]:
                raise ValueError("Inconsistent mining result")
            rows.append(row)
    return rows


def run(args):
    from aligndit.rl.awm_model import CHECKPOINT_SHA256, CONFIG_PATH, build_source, load_composed_config

    config = load_composed_config(CONFIG_PATH)
    records, hashes = _read_manifests(config.datasets)
    pairs = candidates(map(json.loads, args.pairs.read_bytes().splitlines()), records, args.history)
    if not pairs:
        raise ValueError("No non-repeated train targets")
    out = args.output
    contract = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "train_sha256": hashes["train"],
        "ordered_pool_sha256": hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest(),
        "asr": str((args.data_root / "faster-whisper-large-v3").resolve()),
        "seed": SEED,
        "group": GROUP,
        "nfe": NFE,
        "quota": args.quota,
    }
    protocol = out / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes()) != contract:
        raise ValueError("Incompatible previous mining protocol")
    _atomic(protocol, (json.dumps(contract, indent=2) + "\n").encode())
    path = out / "scores.jsonl"
    rows = resume(path, pairs)
    used = {r["reference_key"] for r in rows if r["tier"] in ("A", "B")}
    save_status(out, rows, args.quota, len(pairs))
    stop = min(len(pairs), args.limit or len(pairs))
    if args.dry_run or len(rows) >= stop or len(used) >= args.quota:
        return

    from faster_whisper import WhisperModel

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    source = build_source(args.data_root, torch.device("cuda:0"), records)
    source.model.eval().requires_grad_(False)
    scorer = SimpleNamespace(
        asr=WhisperModel(contract["asr"], device="cuda", device_index=0, compute_type="float16", local_files_only=True)
    )
    started, initial = time.monotonic(), len(rows)
    with tempfile.TemporaryDirectory() as folder, path.open("a", buffering=1) as f:
        for p in pairs[initial:stop]:
            if p["reference_key"] in used:
                row = dict(p, tier="used_reference")
            else:
                row = screen(source, scorer, p, Path(folder), args.verify_batch)
                if row["edits"]:
                    args.verify_batch = False
                if row["tier"] in ("A", "B"):
                    used.add(row["reference_key"])
            f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            n = len(rows)
            if n - initial <= 8 or n % 10 == 0:
                print(
                    f"{n}/{len(pairs)} accepted={len(used)} {row['tier']} {(time.monotonic() - started) / (n - initial):.2f}s/pair",
                    flush=True,
                )
            if len(used) >= args.quota:
                break
            if n % 50 == 0:
                save_status(out, rows, args.quota, len(pairs))
    save_status(out, rows, args.quota, len(pairs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("runs/grpo_awm")
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--pairs", type=Path, default=root / "cache_hard/mine_pool.jsonl")
    p.add_argument("--output", type=Path, default=root / "mine_unstable")
    p.add_argument("--history", type=Path, default=root / "voxdub_150k_cross/train")
    p.add_argument("--limit", type=int, default=0, help="Stop after this many records in total (0 for all)")
    p.add_argument("--quota", type=int, default=800)
    p.add_argument("--verify-batch", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Validate the pool and saved scores without using CUDA")
    args = p.parse_args()
    if args.limit < 0 or args.quota < 1:
        p.error("Expected a positive quota and non-negative limit")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

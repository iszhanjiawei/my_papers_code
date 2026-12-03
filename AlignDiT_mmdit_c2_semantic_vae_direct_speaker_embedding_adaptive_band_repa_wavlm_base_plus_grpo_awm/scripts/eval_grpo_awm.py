"""Run the historical same-clip S1 and cross-utterance GT-dialogue S2 on an exported EMA checkpoint."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
BENCH = PROJECT.parents[1] / "Video-to-Speech-benchmark"
BUNDLE = PROJECT.parent / "celebvdub_setting2"
DATA = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data")
CONFIG = SRC / "aligndit/config/finetune_celebvdub_mm_c2_svae_speaker_adaptive_band_repa_wavlm_base_plus.yaml"
S1 = "aligndit.script.eval.infer_celebvdub_semantic_vae_s1"
S2 = "aligndit.script.eval.infer_celebvdub_setting2_dubbing"
METRICS = ("spksim", "wer", "emosim", "avsync")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command(args, env, dry=False):
    args = list(map(str, args))
    print(shlex.join(args), flush=True)
    if not dry:
        subprocess.run(args, env=env, cwd=PROJECT, check=True)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def preflight(setting, manifest):
    import numpy as np
    from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import load_test_records

    rows = read_rows(manifest)
    ids = {row["id"] for row in rows}
    if len(rows) != (213 if setting == "s1" else 115) or len(ids) != len(rows):
        raise ValueError(f"Invalid evaluation manifest coverage: {manifest}")
    mouth = BENCH / ("setting1/media/all_mouth_video" if setting == "s1" else "setting2/media/mouth_video")
    for row in rows:
        if (row["id"] == row["reference_id"]) != (setting == "s1"):
            raise ValueError(f"Invalid reference protocol for {row['id']}")
        for item in [row["gt_av_feature"], row["target_audio"], row["target_text_path"],
                     row["reference_audio"], mouth / (row["id"] + ".mp4")]:
            if not Path(item).is_file():
                raise FileNotFoundError(item)
    if setting == "s1":
        inputs = load_test_records(DATA / "CelebVDub_svae1000k_sample_seed666_fp32", DATA / "celebvdub_test_s1.lst")
        durations = {r["utterance_key"].removeprefix("celebvdub/"): r["original_num_samples"] for r in inputs}
    else:
        inputs = read_rows(BUNDLE / "inference.jsonl")
        ref = {r["id"]: r["reference_id"] for r in inputs}
        if ref != {r["id"]: r["reference_id"] for r in rows} or len(set(ref.values())) != 83:
            raise ValueError("S2 generation and evaluator use different targets or cross-utterance references")
        durations = {r["id"]: 640 * len(np.load(BUNDLE / r["video_feature"], mmap_mode="r")) for r in inputs}
    if ids != set(durations):
        raise ValueError(f"Generation and evaluation IDs differ: {setting}")
    return rows, durations, mouth


def generate(args, setting, dest, env):
    params = ["--checkpoint", args.checkpoint, "--step", args.step, "--config", CONFIG, "--output-dir", dest,
              "--seed", 0, "--nfe", 32, "--sway", -1, "--cfg-text", 5, "--cfg-video", 2]
    runner = [sys.executable, "-u", "-m"]
    if setting == "s1":
        command(runner + [S1, *params, "--device", "cuda:0"], env, args.dry_run)
    else:
        cmd = runner + [S2, *params, "--gpu", args.gpu, "--manifest", BUNDLE / "inference.jsonl",
                        "--target-text-dir", BUNDLE / "text", "--text-input-mode", "reference-target",
                        "--method-name", f"GRPO_AWM_{args.step}",
                        "--reference-cache", args.cache / "grpo_awm_setting2_references",
                        "--gpu-lock", f"/tmp/alignDiT_idea6_vts_gpu{args.gpu}.lock"]
        # The native S2 preflight audits the GT-text package and video checksums without loading a GPU.
        if args.dry_run:
            command(cmd + ["--dry-run"], env)
        else:
            args.cache.mkdir(parents=True, exist_ok=True)
            with (args.cache / ".grpo_awm_setting2_references.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                command(cmd, env)


def verify_generation(setting, generated, durations, checkpoint_hash):
    import numpy as np
    import soundfile as sf

    hashes = {}
    if setting == "s1":
        summary = json.loads((generated / "inference_summary.json").read_text())
        actual_hash = summary["checkpoint"]["sha256"]
        expected = {r["relative_path"].removesuffix(".wav"): r["sha256"] for r in summary["outputs"]}
    else:
        cfg = json.loads((generated / "run_config.json").read_text())
        if not cfg["target_gt_text_read"] or cfg["target_gt_audio_read"] or cfg["target_acoustic_cache_read"]:
            raise ValueError("S2 input provenance differs from the GT-dialogue dubbing protocol")
        actual_hash = cfg["checkpoint_sha256"]
        summary = json.loads((generated / "inference_summary.json").read_text())
        expected = {r["id"]: r["audio_sha256"] for r in summary["outputs"]}
    if actual_hash != checkpoint_hash or set(expected) != set(durations):
        raise ValueError(f"Existing outputs belong to another checkpoint or test list: {generated}")
    for ident, size in durations.items():
        wav = generated / (ident + ".wav")
        audio, rate = sf.read(wav, always_2d=True)
        if rate != 16000 or audio.shape != (size, 1) or not np.isfinite(audio).all():
            raise ValueError(f"Bad sample count, rate or waveform: {wav}")
        hashes[ident] = sha(wav)
        if hashes[ident] != expected[ident]:
            raise ValueError(f"Generated waveform changed: {wav}")
    return hashes


def score_s1(metric, dest, rows, hashes, manifest, report, env, dry):
    # The historic S1 speaker evaluator handles multi-channel prompts differently from S2.
    # Use its native input ordering, normalization and per-file evaluation on every metric.
    task = "sim" if metric == "spksim" else metric
    evaluator = SRC / "aligndit/script/eval/eval_celebvdub_test.py"
    command([sys.executable, "-u", evaluator, "-e", task, "-l", "en", "-g", dest, "-n", 1,
             "--test-list", DATA / "celebvdub_test_s1.lst", "--celebvdub-root", DATA / "CelebVDub",
             "--wavlm_ckpt", DATA / "wavlm_large_finetune.pth", "--wavlm_base_ckpt", DATA / "wavlm_large_s3prl.pt",
             "--asr_ckpt", DATA / "faster-whisper-large-v3", "--emo_ckpt", DATA / "emotion2vec_plus_large",
             "--gt_av_feat", DATA / "CelebVDub/avhubert_feat"], env, dry)
    if dry:
        return
    from jiwer import compute_measures

    lines = (dest / f"_{task}_results.jsonl").read_text().splitlines()
    results = [json.loads(line) for line in lines if line.startswith("{")]
    ordered = {r["id"]: r for r in rows}
    ids = ["test/" + line.strip() for line in (DATA / "celebvdub_test_s1.lst").read_text().splitlines() if line.strip()]
    if len(results) != len(ids) or any(r["wav"] != Path(ident).name for ident, r in zip(ids, results)):
        raise ValueError(f"Incomplete or unordered S1 scores: {task}")
    by_id = {ident: dict(r, id=ident, reference_id=ordered[ident]["reference_id"]) for ident, r in zip(ids, results)}
    if task == "wer":
        counts = compute_measures([r["truth"] for r in results], [r["hypo"] for r in results])
        score, units = counts["wer"] * 100, "percent_corpus_micro"
    else:
        score, units = sum(r[task] for r in results) / len(results), "mean_cosine"
    record = {"score": score, "units": units, "n": len(results), "metric": metric,
              "results": [by_id[r["id"]] for r in rows], "generated_audio_sha256": hashes,
              "manifest_sha256": sha(manifest), "evaluator_sha256": sha(evaluator)}
    report.with_suffix(".tmp").write_text(json.dumps(record, allow_nan=False) + "\n")
    report.with_suffix(".tmp").replace(report)


def evaluate(args, setting, checkpoint_hash, env):
    tag = "setting1" if setting == "s1" else "setting2"
    manifest = BENCH / tag / "evaluation.jsonl"
    rows, durations, mouths = preflight(setting, manifest)
    dest = args.output / ("grpo_awm_" + args.checkpoint.stem) / tag
    print(f"{tag}: {len(rows)} targets, {len(set(r['reference_id'] for r in rows))} references, output={dest}", flush=True)
    if args.dry_run:
        generate(args, setting, dest, env)
        hashes = {}
    else:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{tag}-") as tmp:
                staged = Path(tmp) / tag
                generate(args, setting, staged, env)
                hashes = verify_generation(setting, staged, durations, checkpoint_hash)
                staged.rename(dest)
        else:
            hashes = verify_generation(setting, dest, durations, checkpoint_hash)
    evaluator = (SRC / "aligndit/script/eval/eval_celebvdub_test.py" if setting == "s1"
                 else BENCH / "scripts/evaluate_setting2.py")
    summary = {}
    for metric in METRICS:
        report = dest / f"{tag}_{metric}.json"
        if not report.exists() or args.dry_run:
            if metric == "avsync":
                cmd = [sys.executable, "-u", "-m", "aligndit.script.misc.extract_avhubert", "--nshard", 1,
                       "--rank", 0, "--v-input-dir", mouths, "--a-input-dir", dest,
                       "--output-dir", dest / "avhubert_feat", "--ckpt-path", DATA / "large_vox_iter5.pt",
                       "--user_dir", DATA / "av_hubert/avhubert/avhubert"]
                command(cmd, dict(env, PYTHONPATH=str(SRC) + os.pathsep + str(DATA / "av_hubert/fairseq/fairseq")), args.dry_run)
            if setting == "s1":
                score_s1(metric, dest, rows, hashes, manifest, report, env, args.dry_run)
            else:
                cmd = [sys.executable, "-u", evaluator, "--generated", dest, "--manifest", manifest, "--metric", metric,
                       "--reference-policy", "cross-reference", "--report-prefix", tag,
                       "--baseline", BENCH / "shared/aligndit_baseline"]
                command(cmd, dict(env, PYTHONPATH=""), args.dry_run)
        if not args.dry_run:
            result = json.loads(report.read_text())
            if (result["manifest_sha256"] != sha(manifest) or result["evaluator_sha256"] != sha(evaluator)
                    or result["generated_audio_sha256"] != hashes or result["n"] != len(rows)
                    or [r["id"] for r in result["results"]] != [r["id"] for r in rows]
                    or not math.isfinite(result["score"])):
                raise ValueError(f"Stale or incomplete evaluation: {report}")
            summary[metric] = {k: result[k] for k in ("score", "units", "n")}
    if not args.dry_run:
        record = {"checkpoint": str(args.checkpoint), "sha256": checkpoint_hash, "update": args.step,
                  "task": "same-clip GT-dialogue dubbing" if setting == "s1" else "cross-utterance GT-dialogue dubbing",
                  "metrics": summary}
        print(json.dumps(record, indent=2))
        path = dest / f"{tag}_summary.json"
        path.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
        path.with_suffix(".tmp").replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Exported model_<absolute update>.pt")
    p.add_argument("--output", type=Path, required=True, help="Parent for checkpoint-specific formal results")
    p.add_argument("--cache", type=Path, required=True, help="Writable parent for cross-utterance reference features")
    p.add_argument("--setting", choices=["s1", "s2", "both"], default="both")
    p.add_argument("--gpu", type=int, default=0, help="Physical GPU index")
    p.add_argument("--dry-run", action="store_true", help="Verify imports, EMA metadata and input lists, without generating audio")
    args = p.parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    match = re.fullmatch(r"model_(\d+)\.pt", args.checkpoint.name)
    if not match or args.gpu < 0:
        p.error("Expected model_<update>.pt and a nonnegative GPU index")
    args.step = int(match.group(1))
    args.output, args.cache = args.output.resolve(), args.cache.resolve()
    sys.path.insert(0, str(SRC))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONPATH=str(SRC), OMP_NUM_THREADS="1")
    for mod in (S1, S2, "aligndit.model.cfm_vt", "f5_tts.model.utils"):
        origin = Path(importlib.util.find_spec(mod).origin).resolve()
        if not origin.is_relative_to(SRC):
            raise RuntimeError(f"Expected copied project source for {mod}: {origin}")
    import torch
    ckpt = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if ckpt.get("update") != args.step or not bool(ckpt["ema_model_state_dict"].get("initted")):
        raise ValueError("Checkpoint filename, update or EMA initialization is invalid")
    del ckpt
    checksum = "" if args.dry_run else sha(args.checkpoint)
    print(f"Verified EMA metadata: update={args.step}; generation source={SRC}", flush=True)
    for setting in (["s1", "s2"] if args.setting == "both" else [args.setting]):
        if args.dry_run:
            evaluate(args, setting, checksum, env)
        else:
            root = args.output / ("grpo_awm_" + args.checkpoint.stem)
            root.mkdir(parents=True, exist_ok=True)
            with (root / f".{setting}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                evaluate(args, setting, checksum, env)


if __name__ == "__main__":
    main()


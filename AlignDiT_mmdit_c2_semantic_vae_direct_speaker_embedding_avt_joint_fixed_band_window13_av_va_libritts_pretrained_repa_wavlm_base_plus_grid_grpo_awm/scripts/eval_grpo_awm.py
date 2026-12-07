"""Evaluate a GRID EMA on the same complete S1 and S2 test protocols as its 100k parent."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from aligndit.script.eval.grid_s1_common import ensure_contract, publish, read, sha

SETTINGS = {"s1": ("setting1_same_clip", "reference-target"),
            "s2": ("setting2_gttext_target_only", "target-only")}


def verified_results(root, expected_sha, mode):
    summary = read(root / "evaluation_summary.json")
    audit = read(root / "verification.json")
    protocol = read(root / "protocol.json")
    assets = read(root / "metric_assets.json")
    if (audit["status"] != "PASS" or not audit["complete"] or audit["succeeded"] != 3274 or audit["failed"]
            or not summary["complete"] or summary["partial_smoke_test"] or summary["count"] != 3274
            or summary["checkpoint"] != protocol["checkpoint"] or protocol["checkpoint"]["weights"] != "EMA"
            or audit["checkpoint_verification"]["sha256"] != expected_sha or protocol["checkpoint"]["sha256"] != expected_sha
            or audit["protocol_sha256"] != sha(root / "protocol.json")
            or audit["evaluation_summary_sha256"] != sha(root / "evaluation_summary.json")
            or summary["metric_assets"]["sha256"] != sha(root / "metric_assets.json")
            or protocol.get("text_conditioning", "reference-target") != mode
            or summary["metrics"]["wer"]["reference_word_count"] != 19644):
        raise ValueError(f"Incomplete or mismatched GRID evaluation in {root}")
    sources = (assets["resume_source_history"][-1]["source_files"]
               if assets.get("resume_source_history") else assets["source_files"])
    comparability = {
        "protocol": {key: value for key, value in protocol.items() if key != "checkpoint"},
        "assets": sorted(asset["sha256"] for asset in assets["assets"]),
        "metric_source_hashes": sorted(source["sha256"] for source in sources),
    }
    return summary, comparability


def snapshot(dest, baseline):
    snapshot_path = dest / "launch_source_snapshot.json"
    baseline_sources = read(baseline / "launch_source_snapshot.json")["source_files"]
    # Capture the same native source/config set that the baseline verifier audited.
    files = []
    for entry in baseline_sources:
        name = Path(entry["path"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Invalid native source path {name}")
        if name.suffix not in {".py", ".yaml", ".yml", ".sh", ".toml", ".cfg"}:
            continue
        path = PROJECT / name
        files.append({"path": str(name), "bytes": path.stat().st_size, "sha256": sha(path)})
    if snapshot_path.exists():
        revision = read(snapshot_path)["git_commit"]
    else:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    ensure_contract(snapshot_path, {"project_dir": str(PROJECT), "git_commit": revision, "source_files": files})


def scores(summary):
    metrics = summary["metrics"]
    return {"spksim": metrics["sim"]["sim"], "wer_percent": metrics["wer"]["wer"] * 100,
            "emosim": metrics["emosim"]["emosim"], "avsync": metrics["avsync"]["avsync"]}


def run(args):
    from aligndit.rl.awm_model import CHECKPOINT_SHA256

    checkpoint = args.checkpoint.resolve(strict=True)
    match = re.fullmatch(r"model_(\d+)\.pt", checkpoint.name)
    if not match or args.gpu < 0 or args.workers_per_gpu < 1:
        raise ValueError("Expected model_<update>.pt, a nonnegative GPU and a positive worker count")
    if not (checkpoint.parent / "speaker_training_contract.json").is_file():
        raise ValueError(f"Missing GRID architecture contract beside {checkpoint}")
    checksum = sha(checkpoint)
    step = int(match.group(1))
    if step < 100000 or (step == 100000 and checksum != CHECKPOINT_SHA256):
        raise ValueError("Expected this experiment's GRID 100k EMA or a later post-training EMA")
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"), PYTHONUNBUFFERED="1")
    for setting in (SETTINGS if args.setting == "both" else [args.setting]):
        label, mode = SETTINGS[setting]
        baseline = args.baseline_root / label
        base, reference = verified_results(baseline, CHECKPOINT_SHA256, mode)
        dest = args.output.resolve() / checkpoint.stem / label
        if dest.resolve() == baseline.resolve():
            raise ValueError("Use a fresh output root separate from the saved 100k evaluation")
        command = [sys.executable, "-u", "-m", "aligndit.script.eval.run_grid_s1", "--checkpoint", str(checkpoint),
                   "--step", str(step), "--setting", setting, "--text-conditioning", mode, "--gpus", str(args.gpu),
                   "--workers-per-gpu", str(args.workers_per_gpu), "--output-dir", str(dest)]
        if args.dry_run:
            print(json.dumps({"verified_100k_baseline": str(baseline), "setting": setting, "metrics": base["metrics"],
                              "planned_command": command}, ensure_ascii=False), flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / ".grpo_eval.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            snapshot(dest, baseline)
            status = dest / "pipeline_status.json"
            if not status.exists() or read(status).get("complete") is not True:
                subprocess.run(command, env=env, cwd=PROJECT, check=True)
            subprocess.run([sys.executable, "-u", "scripts/verify_grid_evaluation.py", "--output-dir", str(dest)],
                           env=env, cwd=PROJECT, check=True)
            result, observed = verified_results(dest, checksum, mode)
            if observed != reference:
                raise ValueError(f"Native test inputs, metric sources/assets or inference settings differ from {baseline}")
            before, after = scores(base), scores(result)
            comparison = {"setting": setting, "text_conditioning": mode, "utterances": 3274, "words": 19644,
                          "baseline": base["checkpoint"], "candidate": result["checkpoint"],
                          "baseline_results": str(baseline), "baseline_metrics": before, "candidate_metrics": after,
                          "difference_candidate_minus_baseline": {key: after[key] - before[key] for key in before},
                          "baseline_word_errors": base["metrics"]["wer"]["word_edit_distance"],
                          "candidate_word_errors": result["metrics"]["wer"]["word_edit_distance"]}
            publish(dest / "comparison_100k.json", comparison)
            print(json.dumps(comparison, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    data = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path,
                        default=data / "evaluations/avt_fixed13_libritts_repa_grid_100k_20261206")
    parser.add_argument("--setting", choices=["s1", "s2", "both"], default="both")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index")
    parser.add_argument("--workers-per-gpu", type=int, default=3,
                        help="Number of independent evaluation shards on this GPU (default: 3)")
    parser.add_argument("--dry-run", action="store_true", help="Check checkpoint and baseline reports without using GPU")
    run(parser.parse_args())

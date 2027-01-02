"""Evaluate the validation-selected or final EMA on a fixed v4 Setting 2 benchmark."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import eval_voxdub_v4 as ev
from select_dual_v4 import select
from aligndit.rl.reward_ablation import ARM

RUN = ev.RUNS / ("voxdub_150k_" + ARM)
SETTING = ev.SETTING
DATASET = os.environ["DUAL_V4_EVAL"]
BASE = ev.OUTPUT / ("mm12_audio6" if ev.CROSSDUB else "mmdit_150k") / SETTING
RESULT = ev.arm_directory(ARM)


def load(path):
    return json.loads(path.read_bytes())


def check_manifest():
    if DATASET not in ("voxdub", "crossdub") or (not ev.CROSSDUB and ev.BENCHMARK != "v4"):
        raise ValueError("Expected VoxDub v4 or CrossDub v4")
    manifest, prompts = ev.get_rows(SETTING)
    _, rows = ev.get_rows(SETTING, evaluation=True)
    base = load(BASE / "run_config.json")
    inputs = load(RUN / "run_config.json")
    if (
        base["manifest_sha256"] != ev.sha(manifest)
        or base["checkpoint_sha256"] != inputs["base_sha256"]
        or base["update"] != 150000
        or len(rows) != (1000 if ev.CROSSDUB else 200)
    ):
        raise ValueError("Baseline and experiment must share the initialization and manifest")
    for row, p in zip(rows, prompts, strict=True):
        if "target_audio" in p or any(row[k] != v for k, v in p.items()):
            raise ValueError(p["id"])
    return rows


def selected():
    data = load(RUN / "dev_selection.json")
    if data != select(RUN) or [r["rl_step"] for r in data["steps"]] != [250, 500, 750, 1000]:
        raise ValueError("Missing or inconsistent validation decisions")
    # If no RL checkpoint improved both dev regimes, label the candidate exploratory.
    row = data["candidate"]
    if Path(row["checkpoint"]) != ev.arm_checkpoint(ARM, row["update"]):
        raise ValueError("Unexpected EMA location")
    return dict(
        update=row["update"], exploratory=data["best"] is None, dev_selection_sha256=ev.sha(RUN / "dev_selection.json")
    )


def report(rows, selection, directory, summary_path):
    cfg = load(directory / "run_config.json")
    prior = load(BASE / "run_config.json")
    for k in ("manifest_sha256", "decoder", "normalization_sha256", "sampler", "target_duration"):
        if cfg[k] != prior[k]:
            raise ValueError(f"Evaluation contract changed: {k}")
    update = selection["update"] if selection else ev.UPDATE
    path = ev.arm_checkpoint(ARM, update)
    if cfg["update"] != update or cfg["checkpoint"] != str(path) or cfg["checkpoint_sha256"] != ev.sha(path):
        raise ValueError("Checkpoint mismatch")
    baseline, _ = ev.audit(BASE, rows)
    scores, _ = ev.audit(directory, rows)
    if scores["wer"]["reference_words"] != baseline["wer"]["reference_words"]:
        raise ValueError("WER denominators differ")
    for row in rows:
        feat = np.load(directory / "avhubert_feat" / (row["id"] + ".npy"), allow_pickle=False)
        if feat.shape != (row["num_frames"], 1024) or not np.isfinite(feat).all():
            raise ValueError(row["id"])
    summary = dict(
        dataset=DATASET,
        setting=2,
        pairs=len(rows),
        selection=selection,
        **({"checkpoint": str(path), "update": update, "policy": "ema",
            "checkpoint_sha256": cfg["checkpoint_sha256"], "manifest_sha256": cfg["manifest_sha256"]}
           if selection is None else {}),
        baseline=baseline,
        rl=scores,
        improved={k: (scores[k]["value"] - baseline[k]["value"]) * (-1 if k == "wer" else 1) > 0 for k in scores},
    )
    ev.save_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("preflight", "infer", *ev.METRICS, "report"))
    p.add_argument("--final-ema", action="store_true", help="Evaluate the 151000 EMA")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    rows = check_manifest()
    if args.phase == "preflight":
        baseline, _ = ev.audit(BASE, rows)
        print(DATASET, BASE, ev.table_values(baseline))
        return
    if args.final_ema:
        if load(RUN / "run_config.json")["steps"] != 1000 or not ev.arm_checkpoint(ARM, ev.UPDATE).is_file():
            raise ValueError("Expected the completed 1,000-step run and final EMA checkpoint")
        choice = None
        directory = ev.OUTPUT / f"mmdit_rl_{ARM}_speakervid_151000" / SETTING
        summary_path = RUN / f"{DATASET}_v4_151000_results.json"
    else:
        choice = selected()
        directory = RESULT
        summary_path = RUN / f"{DATASET}_v4_results.json"
    if args.phase == "infer":
        ev.infer(ARM, choice, directory=directory)
        return
    config = load(directory / "run_config.json")
    expected = choice["update"] if choice else ev.UPDATE
    if config.get("dev_selection") != choice or config["update"] != expected:
        raise ValueError("Generated audio does not match the requested EMA checkpoint")
    if args.phase == "report":
        report(rows, choice, directory, summary_path)
    else:
        ev.evaluate(ARM, args.phase, directory=directory)


if __name__ == "__main__":
    main()

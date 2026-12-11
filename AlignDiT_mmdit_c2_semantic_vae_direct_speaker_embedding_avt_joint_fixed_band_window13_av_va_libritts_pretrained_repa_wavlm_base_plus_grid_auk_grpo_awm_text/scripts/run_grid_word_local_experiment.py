"""Train paired A/B GRID arms, select on development, and confirm the chosen EMA once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
OLD_RUN = PROJECT / "runs/grid_six_word_awm_no_q_834_fourlane"
PRIOR = OLD_RUN / "checkpoints/model_101000.pt"
SETTINGS = ("s1", "s2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def launch(root, stage, module, args, env):
    stamp = datetime.now(timezone.utc).isoformat()
    cmd = [sys.executable, "-u", "-m", "aligndit.rl_grid_word_local." + module, *map(str, args)]
    log = root / (stage + ".log")
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        proc = subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        publish(root/"status.json", dict(stage=stage, started=stamp, pid=proc.pid, log=str(log), cmd=cmd))
        print(f"{stamp}  {stage}  pid={proc.pid}  log={log}", flush=True)
        rc = proc.wait()
        if rc:
            raise RuntimeError(f"{stage} exited {rc}. See {log}")


def wer(dev_report):
    return {s: dev_report["protocol_metrics"][s]["corpus_wer_pct"] for s in SETTINGS}


def rank(candidate, previous):
    # Prefer checkpoints that improve both settings compared with the prior RL run.
    regresses = any(candidate["wer"][s] > previous[s] for s in SETTINGS)
    return regresses, sum(candidate["wer"].values()) / 2, candidate["arm"] != "A", candidate["step"]


def experiment(root):
    previous = wer(read(OLD_RUN/"dev/step_001000.json"))
    checks = [Path(__file__).resolve(), *(PROJECT/"src/aligndit/rl_grid_word_local").glob("*.py")]
    plan = dict(base_update=100000, prior_checkpoint=str(PRIOR), prior_quick_dev_wer=previous,
                pilot_steps_per_arm=500, winning_arm_final_step=1000,
                checkpoint_candidates=[250, 500, 750, 1000], conditions_per_step=8, candidates_per_condition=4,
                local_weight_B=0.5, local_weight_A=0, matched_conditions_first_steps=500,
                development_targets=256, locked_confirmation_targets=1222, official_targets=3274,
                threshold="at least one absolute WER percentage point below previous RL in each Setting",
                source_sha256={str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(checks)})
    plan_path = root/"experiment_plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Experiment plan or source changed since launch")
    publish(plan_path, plan)
    env = dict(os.environ, PYTHONPATH=str(PROJECT/"src"), PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    arms = {"A": root/"A_sentence", "B": root/"B_word_local"}

    def train(arm, steps):
        path = arms[arm]
        if (path/"latest.json").exists() and read(path/"latest.json")["rl_step"] >= steps and (
                path/"dev"/f"step_{steps:06d}.json").is_file():
            return
        args = ["--output", path, "--steps", steps, "--local-weight", 0.5 if arm == "B" else 0]
        if arm == "A":
            args += ["--matched-batches", arms["B"], "--matched-steps", 500]
        launch(root, f"{arm}_{steps}", "train", args, env)

    def candidate(arm, step):
        ckpt = arms[arm]/"checkpoints"/f"model_{100000+step}.pt"
        report = read(arms[arm]/"dev"/f"step_{step:06d}.json")
        if not ckpt.is_file() or len(report["groups"]) != 512:
            raise ValueError(f"Incomplete model or dev coverage: {arm} {step}")
        expected = identity_pairs(read(OLD_RUN/"dev/step_001000.json"))
        if identity_pairs(report) != expected or len(expected) != 512:
            raise ValueError(f"Development conditions differ: {arm} {step}")
        return dict(arm=arm, step=step, checkpoint=str(ckpt), wer=wer(report))

    train("B", 500)
    train("A", 500)
    mid = [candidate(arm, 500) for arm in arms]
    winner = min(mid, key=lambda c: rank(c, previous))["arm"]
    publish(root/"pilot_decision.json", dict(compared=mid, continue_arm=winner, prior_wer=previous))
    train(winner, 1000)
    candidates = [candidate(arm, step) for arm in arms for step in (250, 500)]
    candidates += [candidate(winner, step) for step in (750, 1000)]
    selected = min(candidates, key=lambda c: rank(c, previous))
    publish(root/"selection.json", dict(candidates=candidates, selected=selected, prior_wer=previous))
    launch(root, "locked_dev", "confirmation", ["--experiment", root, "--checkpoint", selected["checkpoint"],
                                                  "--prior-checkpoint", PRIOR], env)
    confirmed = read(root/"confirmation/summary.json")
    if confirmed["substantial_vs_prior"]:
        launch(root, "formal", "formal_wer", ["--experiment", root, "--checkpoint", selected["checkpoint"]], env)
    official = root/"formal_wer/summary.json"
    publish(root/"status.json", dict(stage="finished", selected=selected, confirmation=str(root/"confirmation/summary.json"),
                                     formal=str(official) if official.is_file() else None,
                                     confirmation_passed=confirmed["substantial_vs_prior"]))


def identity_pairs(report):
    return {(g["target_key"], g["reference_key"], g["target_text"], g["protocol"]) for g in report["groups"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=PROJECT/"runs/grid_auk_word_local_v2")
    root = parser.parse_args().experiment.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            experiment(root)
        except Exception as exc:
            state = read(root/"status.json") if (root/"status.json").exists() else {}
            publish(root/"status.json", dict(state, failed=True, reason=str(exc)))
            raise


if __name__ == "__main__":
    main()

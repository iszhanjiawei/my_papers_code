"""Select a saved EMA on RL-dev, then evaluate it on both locked dubbing protocols."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def select_checkpoint(run):
    def load(path):
        result = json.loads(path.read_text())
        if result.get("policy") != "ema":
            raise ValueError(f"Dev report must score the checkpoint EMA: {path}")
        return result

    baseline = load(run / "dev/step_000000.json")
    base = baseline["reward_means"]

    def ids(report):
        return [(group["target_key"], group["reference_key"], group["candidates"][0]["seed"])
                for group in report["records"]]

    rows = []
    for path in sorted((run / "dev").glob("step_*.json")):
        report = load(path)
        step = report["rl_step"]
        ckpt = run / "checkpoints" / f"model_{150000 + step}.pt"
        if not step or not ckpt.exists():
            continue
        if ids(report) != ids(baseline):
            raise ValueError("Dev utterances, references, or sampling seeds changed across checkpoints")
        metrics = report["reward_means"]
        eligible = (metrics["corpus_wer_pct"] <= base["corpus_wer_pct"]
                    and metrics["sync"] >= base["sync"] and metrics["emo"] >= base["emo"])
        rows.append(dict(step=step, checkpoint=str(ckpt), metrics=metrics, eligible=eligible))
    if not rows:
        raise ValueError("No saved and dev-evaluated post-training checkpoint available")
    eligible = [row for row in rows if row["eligible"]]
    if eligible:
        chosen = max(eligible, key=lambda row: (row["metrics"]["spk"], -row["step"]))
        reason = "highest dev SPKSIM with dev corpus WER, AVSync and EMOSIM at least as good as base"
    else:
        chosen = max(rows, key=lambda row: row["step"])
        reason = "exploratory final dev-evaluated checkpoint; no checkpoint met all three constraints"
    return {"selected": chosen, "reason": reason, "baseline": base, "candidates": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    report = select_checkpoint(run)
    dest = run / "selection.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)
    print(report["reason"], report["selected"]["checkpoint"], flush=True)
    if not args.select_only:
        subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("eval_grpo_awm.py")),
                        "--checkpoint", report["selected"]["checkpoint"], "--output", str(run / "formal_eval"),
                        "--cache", str(run / "formal_cache"), "--setting", "both", "--gpu", str(args.gpu)], check=True)


if __name__ == "__main__":
    main()

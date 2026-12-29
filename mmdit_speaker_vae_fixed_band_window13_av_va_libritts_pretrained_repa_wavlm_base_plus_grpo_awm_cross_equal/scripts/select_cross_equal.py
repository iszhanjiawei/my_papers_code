"""Compare retained EMA checkpoints on two fixed dev regimes. No test inputs."""

import argparse
import json
import math
import statistics
import tempfile
from pathlib import Path

REGIMES = ("short", "standard")
SIM = {"spksim": "spk", "emosim": "emo", "avsync": "sync"}
WER = "corpus_wer_pct"
EPS = 1e-12


def read_dev(path, seed):
    data = json.loads(path.read_text())
    step = data["rl_step"]
    if path.name != f"step_{step:06d}.json" or step < 0 or data["policy"] != "ema" or data["sampling_seed"] != seed:
        raise ValueError(f"Wrong step, policy or sampling seed in {path}")
    groups = {key: {} for key in REGIMES}
    for row in data["records"]:
        regime = row["ref_regime"]
        target, ref = row["target_key"], row["reference_key"]
        if (
            regime not in groups
            or target in groups[regime]
            or row["protocol"] != "s2"
            or not target.startswith("celebvdub/train/")
            or not ref.startswith("celebvdub/train/")
        ):
            raise ValueError(f"Unexpected or duplicate dev record {regime}/{target} in {path}")
        (cand,) = row["candidates"]
        words, edits = cand["wer"]["words"], cand["wer"]["edits"]
        if (
            cand["candidate"] != 0
            or type(cand["seed"]) is not int
            or type(words) is not int
            or words < 1
            or type(edits) is not int
            or edits < 0
            or not all(math.isfinite(cand["reward"][k]) for k in SIM.values())
        ):
            raise ValueError(f"Invalid candidate {regime}/{target} in {path}")
        groups[regime][target] = (ref, cand["seed"], words, edits, cand["reward"])
    if not all(groups.values()):
        raise ValueError(f"Missing dev regime in {path}")
    signature = {name: {target: row[:3] for target, row in rows.items()} for name, rows in groups.items()}
    return step, signature, groups


def summarize(rows):
    words = sum(row[2] for row in rows)
    edits = sum(row[3] for row in rows)
    values = {key: [row[4][field] for row in rows] for key, field in SIM.items()}
    means = {key: statistics.fmean(v) for key, v in values.items()}
    # Influence on corpus WER, in percentage points, with the same word weighting as the score.
    rate = edits / words
    values[WER] = [100 * (row[3] - rate * row[2]) / (words / len(rows)) for row in rows]
    scales = {key: statistics.pstdev(v) for key, v in values.items()}
    return dict(n=len(rows), words=words, edits=edits, corpus_wer_pct=100 * rate, **means), scales


def select(root):
    root = Path(root).resolve()
    cfg = json.loads((root / "run_config.json").read_text())
    dev = root / "dev"
    _, expected, baseline = read_dev(dev / "step_000000.json", cfg["seed"])
    if "dev_targets" in cfg and sum(map(len, baseline.values())) != cfg["dev_targets"]:
        raise ValueError("Baseline dev size does not match run_config.json")
    scales = {}
    base = {}
    for name, rows in baseline.items():
        base[name], scales[name] = summarize(rows.values())
    results = []
    for path in sorted(dev.glob("step_*.json")):
        step, signature, groups = read_dev(path, cfg["seed"])
        if signature != expected:
            raise ValueError(f"Dev pairs, candidate seeds or word counts changed in {path}")
        if step == 0:
            continue
        update = cfg["base_update"] + step
        ckpt = root / "checkpoints" / f"model_{update}.pt"
        if not ckpt.is_file() or not ckpt.stat().st_size:
            raise FileNotFoundError(ckpt)
        scores = {}
        for name, rows in groups.items():
            raw, _ = summarize(rows.values())
            gains = {k: (raw[k] - base[name][k]) * (-1 if k == WER else 1) for k in scales[name]}
            z = {k: gains[k] / sd if sd > EPS else 0.0 for k, sd in scales[name].items()}
            scores[name] = dict(**raw, oriented_delta=gains, scaled_gain=z, score=statistics.fmean(z.values()))
        both = [v["score"] for v in scores.values()]
        safe = all(min(v["oriented_delta"].values()) >= -EPS for v in scores.values())
        results.append(
            dict(
                rl_step=step,
                update=update,
                checkpoint=str(ckpt),
                regimes=scores,
                no_regression=safe,
                worst_gain=min(both),
                mean_gain=statistics.fmean(both),
            )
        )

    def rank(r):
        return r["no_regression"], r["worst_gain"], r["mean_gain"], -r["rl_step"]

    best = max((r for r in results if r["worst_gain"] > EPS), key=rank, default=None)
    candidate = best or max(results, key=lambda r: rank(r)[1:], default=None)
    return {
        "policy": "ema",
        "sampling_seed": cfg["seed"],
        "rule": (
            "Equal mean of four oriented gains per regime, scaled by baseline population SD. "
            "WER uses 100*(edits_i - corpus_rate*words_i)/mean_words. Constant metrics contribute "
            "zero but still count toward no_regression. Require positive gain in both regimes. "
            "Prefer no raw regression on any metric in either regime, then maximize the worse "
            "regime, then the equal-regime mean, then prefer the earliest update. "
            "Without dual improvement keep the baseline and report only an exploratory candidate."
        ),
        "baseline": {
            "update": cfg["base_update"],
            "checkpoint": cfg["base_checkpoint"],
            "regimes": base,
            "population_sd": scales,
        },
        "steps": results,
        "best": best,
        "candidate": candidate,
        "recommended_checkpoint": best["checkpoint"] if best else cfg["base_checkpoint"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output.resolve()
    result = select(root)
    dest = root / "dev_selection.json"
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as stream:
        stream.write(payload)
    Path(stream.name).replace(dest)
    print(dest)
    print("Recommended EMA", result["recommended_checkpoint"])

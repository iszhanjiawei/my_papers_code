"""Compare two GRID AWM rollout traces without using GPU hardware."""

import argparse
import json
import math
from pathlib import Path


GROUP_KEYS = ("target_key", "target_text", "reference_key", "protocol")
COUNTS = ("edits", "words", "substitutions", "deletions", "insertions")
CANDIDATE_KEYS = ("seed", "hypothesis", "raw_hypothesis", *COUNTS)
# Tolerances are (absolute, relative). Whisper uses half precision. The
# optimizer uses FP32 with TF32 matrix multiplication enabled.
TOLERANCES = {
    "mean_target_nll": (5e-4, 1e-4),
    "q": (1e-4, 1e-4),
    "reward": (3e-5, 0),
    "advantage": (2e-4, 1e-4),
    "fm": (1e-5, 1e-4),
    "policy": (5e-6, 1e-4),
    "total": (5e-6, 1e-4),
    "reference_velocity": (2e-8, 1e-3),
    "gradient_norm": (1e-5, 2e-4),
}


class Comparison:
    def __init__(self):
        self.maximum_abs_difference = {}
        self.candidate_count = 0

    def fields(self, original, candidate, names, location):
        for name in names:
            a, b = original[name], candidate[name]
            if name not in TOLERANCES:
                if a != b:
                    raise ValueError(f"{location}/{name}: {a!r} != {b!r}")
                continue
            absolute, relative = TOLERANCES[name]
            if not (math.isfinite(a) and math.isfinite(b) and
                    math.isclose(a, b, abs_tol=absolute, rel_tol=relative)):
                raise ValueError(f"{location}/{name}: {a} != {b} (atol={absolute}, rtol={relative})")
            self.maximum_abs_difference[name] = max(abs(a - b), self.maximum_abs_difference.get(name, 0))

    def groups(self, original, candidate, location, is_train):
        if not original or len(original) != len(candidate):
            raise ValueError(f"{location}: group counts {len(original)}, {len(candidate)}")
        score_fields = (*CANDIDATE_KEYS, "mean_target_nll", "q", "reward")
        if is_train:
            score_fields += ("advantage",)
        for group_index, (a, b) in enumerate(zip(original, candidate, strict=True)):
            group = f"{location}/group_{group_index}"
            self.fields(a, b, GROUP_KEYS, group)
            left, right = a["candidates"], b["candidates"]
            if not left or len(left) != len(right):
                raise ValueError(f"{group}: candidate counts {len(left)}, {len(right)}")
            for index, (x, y) in enumerate(zip(left, right, strict=True)):
                self.fields(x, y, score_fields, f"{group}/candidate_{index}")
                self.candidate_count += 1

    def step(self, paths, stage, number):
        name = f"{stage}/step_{number:06d}.json"
        a, b = (json.loads((root / name).read_text()) for root in paths)
        key = "rl_step" if stage == "train" else "step"
        if a[key] != number or b[key] != number:
            raise ValueError(f"{name}: expected step {number}, got {a[key]} and {b[key]}")
        self.groups(a["groups"], b["groups"], name, stage == "train")
        summary = (*COUNTS, "corpus_wer_pct", "q", "reward")
        if stage == "train":
            self.fields(a["loss"], b["loss"], ("fm", "policy", "total", "reference_velocity"), name)
            self.fields(a["stats"], b["stats"], (*summary, "active_groups", "all_correct_groups", "gradient_norm"), name)
        else:
            self.fields(a, b, ("seed",), name)
            for protocol in ("s1", "s2"):
                self.fields(a["protocol_metrics"][protocol], b["protocol_metrics"][protocol], summary, f"{name}/{protocol}")


def available_steps(paths, stage):
    left, right = ({int(p.stem.split("_")[1]) for p in (root / stage).glob("step_*.json")} for root in paths)
    if not left or left != right:
        raise ValueError(f"{stage}: missing or different step sets: {sorted(left)} and {sorted(right)}")
    return sorted(left)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("parallel", type=Path)
    parser.add_argument("--steps", nargs="+", type=int, help="Training steps to check. Default compares all files.")
    parser.add_argument("--dev", action="store_true", help="Also compare every saved development trace in both runs.")
    args = parser.parse_args()
    paths = (args.serial, args.parallel)
    check = Comparison()
    try:
        steps = args.steps or available_steps(paths, "train")
        for number in steps:
            check.step(paths, "train", number)
        dev_steps = available_steps(paths, "dev") if args.dev else []
        for number in dev_steps:
            check.step(paths, "dev", number)
    except (OSError, KeyError, TypeError, ValueError) as err:
        parser.exit(1, f"Trace comparison failed: {err}\n")
    print(json.dumps({"train_steps": steps, "dev_steps": dev_steps, "candidates_compared": check.candidate_count,
                      "maximum_abs_difference": check.maximum_abs_difference}, indent=2))


if __name__ == "__main__":
    main()

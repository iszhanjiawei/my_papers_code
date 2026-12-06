"""Select GRID EMAs on paired development conditions drawn from the training split."""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
PROTOCOLS = ("s1", "s2")
REWARD_KEYS = ("text", "sync", "spk", "emo")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def aggregate(groups):
    from aligndit.rl.train_awm import dev_metrics

    result = {}
    for protocol in PROTOCOLS:
        records = [g for g in groups if g["protocol"] == protocol]
        if not records:
            raise ValueError(f"No samples for {protocol}")
        counts = [g["candidates"][0]["wer"] for g in records]
        result[protocol] = dict(
            dev_metrics(records),
            n=len(records),
            edits=sum(c["edits"] for c in counts),
            words=sum(c["words"] for c in counts),
        )
    return result


def verify_groups(groups, pairs, seed):
    from aligndit.rl.experiment_data import seed_for

    if len(groups) != len(pairs):
        raise ValueError("Incomplete paired development report")
    for g, p in zip(groups, pairs):
        if any(g[k] != p[k] for k in ("target_key", "reference_key", "protocol")):
            raise ValueError(f"Different development target, reference or protocol at {p['target_key']}")
        cs = g["candidates"]
        if len(cs) != 1 or cs[0]["seed"] != seed_for(seed, "dev", p["target_key"], 0):
            raise ValueError(f"Different development generation seed at {p['target_key']}")
        c = cs[0]
        for key in REWARD_KEYS:
            if not math.isfinite(c["reward"][key]):
                raise ValueError(f"Invalid reward {key} at {p['target_key']}")
        if c["wer"]["words"] <= 0 or c["wer"]["edits"] < 0:
            raise ValueError(f"Invalid WER counts at {p['target_key']}")


def checked_report(path, pairs, seed, step):
    r = read_json(path)
    if r["policy"] != "ema" or r["rl_step"] != step or r["sampling_seed"] != seed:
        raise ValueError(f"Wrong policy, update or seed in {path}")
    verify_groups(r["records"], pairs, seed)
    scores = aggregate(r["records"])
    for protocol in PROTOCOLS:
        for key in (*REWARD_KEYS, "corpus_wer_pct"):
            if not math.isclose(scores[protocol][key], r["protocol_metrics"][protocol][key], abs_tol=1e-10):
                raise ValueError(f"Invalid aggregate {protocol} {key} in {path}")
    return r


def comparison(step, scores, baseline):
    delta = {p: {k: scores[p][k] - baseline[p][k] for k in (*REWARD_KEYS, "corpus_wer_pct")} for p in PROTOCOLS}
    w1, w2 = (delta[p]["corpus_wer_pct"] for p in PROTOCOLS)
    ds = delta["s1"]["spk"]
    eligible = w1 <= 0 and w2 <= 0 and ds >= 0
    return {
        "step": step,
        "eligible": eligible,
        "rank_key": [int(not eligible), max(w1, w2), (w1 + w2) / 2, -ds, step],
        "metrics": scores,
        "delta": delta,
    }


def checkpoint(run, step):
    from aligndit.rl.awm_model import BASE_UPDATE

    if step == 0:
        return Path(read_json(run / "run_config.json")["checkpoint"])
    return run / "checkpoints" / f"model_{BASE_UPDATE + step}.pt"


def native_report(path, args, pairs, seed, step):
    cfg = read_json(path.parent.parent / "run_config.json")
    if cfg["nfe"] != args.nfe or Path(cfg["data_root"]).resolve() != args.data_root:
        raise ValueError(f"Development data or sampling NFE differ for {path}")
    return checked_report(path, pairs, seed, step)


def score_missing(args, pairs, step, seed, dest, source, scorer, checkpoint_sha):
    from aligndit.rl.train_awm import generate

    # Each completed chunk is atomic. A killed job redoes at most 16 generations.
    partial = dest.parent / (dest.stem + "_partial")
    fingerprint = {
        "seed": seed,
        "step": step,
        "checkpoint_sha256": checkpoint_sha,
        "nfe": args.nfe,
        "evaluator_sha256": args.evaluator_sha,
    }
    meta = partial / "identity.json"
    if meta.exists() and read_json(meta) != fingerprint:
        raise ValueError(f"Incompatible partial evaluation in {partial}")
    if not meta.exists():
        write_json(meta, fingerprint)
    groups = []
    for start in range(0, len(pairs), 16):
        chunk = partial / f"{start:05d}.json"
        subset = pairs[start : start + 16]
        if chunk.exists():
            batch = read_json(chunk)
        else:
            batch = []
            for pair in subset:
                _, _, g = generate(source, scorer, pair, 1, (seed, "dev"), args.nfe, False)
                g["protocol"] = pair["protocol"]
                batch.append(g)
            verify_groups(batch, subset, seed)
            write_json(chunk, batch)
        verify_groups(batch, subset, seed)
        groups.extend(batch)
        print(f"dev EMA step={step} seed={seed} {len(groups)}/{len(pairs)}", flush=True)
    report = {
        "rl_step": step,
        "policy": "ema",
        "sampling_seed": seed,
        "records": groups,
        "provenance": fingerprint,
        "protocol_metrics": aggregate(groups),
    }
    write_json(dest, report)
    return report


def evaluate_grid(args, pairs, steps, seeds, existing):
    import torch

    from aligndit.rl.awm_model import BASE_UPDATE, CHECKPOINT_SHA256, build_source
    from aligndit.rl.rewards import RewardScorer

    torch.set_float32_matmul_precision("high")
    source = scorer = None
    try:
        for step in sorted(steps):
            loaded = False
            checksum = CHECKPOINT_SHA256 if step == 0 else None
            for seed in seeds:
                if (step, seed) in existing:
                    continue
                dest = args.output / f"seed_{seed}" / f"step_{step:06d}.json"
                if checksum is None:
                    checksum = digest(checkpoint(args.run, step))
                if dest.exists():
                    r = checked_report(dest, pairs, seed, step)
                    if (
                        r["provenance"]["checkpoint_sha256"] != checksum
                        or r["provenance"]["nfe"] != args.nfe
                        or r["provenance"]["evaluator_sha256"] != args.evaluator_sha
                    ):
                        raise ValueError(f"Incompatible checkpoint, sampler or scoring code in {dest}")
                else:
                    if source is None:
                        source = build_source(args.data_root, torch.device(args.policy_device), checkpoint(args.run, 0))
                        source.model.eval().requires_grad_(False)
                        scorer = RewardScorer(args.data_root, args.cache_root, torch.device(args.reward_device))
                    if step and not loaded:
                        ckpt = torch.load(checkpoint(args.run, step), map_location="cpu", mmap=True, weights_only=True)
                        state = ckpt["ema_model_state_dict"]
                        if not bool(state["initted"]) or ckpt["update"] != BASE_UPDATE + step:
                            raise ValueError(f"Invalid EMA checkpoint at step {step}")
                        source.model.load_state_dict(
                            {k.removeprefix("ema_model."): v for k, v in state.items() if k.startswith("ema_model.")},
                            strict=True,
                        )
                        del ckpt, state
                        loaded = True
                    r = score_missing(args, pairs, step, seed, dest, source, scorer, checksum)
                existing[step, seed] = r
    finally:
        if scorer is not None:
            scorer.close()


def run(args):
    from aligndit.rl.experiment_data import formal_dev_pairs, read_splits

    cfg = read_json(args.run / "run_config.json")
    args.data_root = Path(cfg["data_root"]).resolve()
    args.nfe = cfg["nfe"]
    seed = cfg["seed"]
    count = args.dev_conditions if args.mode == "historical" else cfg["dev_conditions"]
    pairs = formal_dev_pairs(read_splits(args.data_root)[1], count, seed)
    code = PROJECT / "src/aligndit/rl"
    source_hashes = read_json(args.run / "source_hashes.json")
    for name, recorded_sha in source_hashes.items():
        if digest(code / name) != recorded_sha:
            raise ValueError(f"Development evaluator differs from the training run: {name}")
    args.evaluator_sha = {**source_hashes, "formal_awm_evaluation.py": digest(Path(__file__))}
    reports = {}

    if args.mode == "historical":
        steps = sorted(set(args.steps))
        if args.baseline_report is not None and 0 in steps:
            reports[0, seed] = native_report(args.baseline_report, args, pairs, seed, 0)
        evaluate_grid(args, pairs, steps, [seed], reports)
        write_json(
            args.output / "historical_summary.json",
            {
                "sampling_seed": seed,
                "targets": count,
                "steps": {str(s): aggregate(reports[s, seed]["records"]) for s in steps},
                "baseline_report": str(args.baseline_report) if args.baseline_report else None,
            },
        )
        return

    last = read_json(args.run / "latest.json")["rl_step"]
    if last != cfg["steps"] or cfg["eval_every"] <= 0:
        raise RuntimeError("The formal training run or its periodic evaluations have not completed")
    steps = sorted({*range(cfg["eval_every"], last + 1, cfg["eval_every"]), last})
    for step in [0, *steps]:
        if step and not checkpoint(args.run, step).is_file():
            raise FileNotFoundError(checkpoint(args.run, step))
        path = args.run / "dev" / f"step_{step:06d}.json"
        reports[step, seed] = native_report(path, args, pairs, seed, step)
    base = aggregate(reports[0, seed]["records"])
    first = [comparison(s, aggregate(reports[s, seed]["records"]), base) for s in steps]
    shortlisted = [row["step"] for row in sorted(first, key=lambda row: row["rank_key"])[:2]]
    seeds = [seed, seed + 1, seed + 2]
    rule = (
        "Prefer both protocol corpus WERs <= baseline and S1 SPKSIM >= baseline. "
        "Then minimize worst protocol WER change, mean WER change, maximize S1 SPKSIM, then take earliest update. Compare the two shortlisted EMAs against the 100k baseline on three seeds."
    )
    write_json(
        args.output / "shortlist.json", {"rule": rule, "seed": seed, "shortlist": shortlisted, "candidates": first}
    )
    evaluate_grid(args, pairs, [0, *shortlisted], seeds, reports)

    def combined(step):
        return aggregate([g for s in seeds for g in reports[step, s]["records"]])

    base = combined(0)
    candidates = sorted([comparison(s, combined(s), base) for s in [0, *shortlisted]], key=lambda row: row["rank_key"])
    selected = candidates[0]
    selected["checkpoint"] = str(checkpoint(args.run, selected["step"]))
    report = {
        "rule": rule,
        "selected": selected,
        "retained_baseline": selected["step"] == 0,
        "seeds": seeds,
        "evaluator_sha256": args.evaluator_sha,
        "baseline": base,
        "candidates": candidates,
        "targets_per_protocol": count,
        "per_seed": {
            str(s): {str(step): aggregate(reports[step, s]["records"]) for step in [0, *shortlisted]} for s in seeds
        },
    }
    write_json(args.output / "selection.json", report)
    print("Selected checkpoint", selected["checkpoint"], "eligible", selected["eligible"], flush=True)
    if not args.skip_formal_test and selected["step"] != 0:
        import torch

        gc.collect()
        torch.cuda.empty_cache()
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(PROJECT / "scripts/eval_grpo_awm.py"),
                "--checkpoint",
                selected["checkpoint"],
                "--output",
                str(args.run / "formal_eval"),
                "--setting",
                "both",
                "--gpu",
                str(args.formal_gpu),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["historical", "finalize"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--policy-device", default="cuda:0")
    parser.add_argument("--reward-device", default="cuda:1")
    parser.add_argument("--formal-gpu", type=int, default=0, help="Physical GPU for locked S1/S2 test inference")
    parser.add_argument(
        "--steps", type=int, nargs="+", default=[0, 50, 100, 150, 200], help="Historical RL updates to score"
    )
    parser.add_argument("--dev-conditions", type=int, default=256, help="Distinct historical development targets")
    parser.add_argument(
        "--baseline-report", type=Path, help="Reuse a formal run's paired GRID 100k baseline report"
    )
    parser.add_argument("--skip-formal-test", action="store_true")
    args = parser.parse_args()
    args.run = args.run.resolve(strict=True)
    if args.mode == "historical" and args.output is None:
        parser.error("--output is required for a historical read-only run")
    args.output = (args.output or args.run / "formal_selection").resolve()
    if args.mode == "historical" and args.output.is_relative_to(args.run):
        parser.error("Use a separate output directory for historical evaluation")
    args.cache_root = args.cache_root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()

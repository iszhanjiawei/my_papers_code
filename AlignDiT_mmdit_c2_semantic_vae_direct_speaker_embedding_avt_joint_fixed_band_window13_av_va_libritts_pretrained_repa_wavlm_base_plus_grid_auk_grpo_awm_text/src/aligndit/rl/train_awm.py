"""Text-only endpoint AWM post-training of the GRID AuK 100k EMA."""

import argparse
import copy
import fcntl
import hashlib
import itertools
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl.awm_model import BASE_UPDATE, CHECKPOINT_SHA256, S2_TEXT_CONDITIONING, build_source, default_checkpoint
from aligndit.rl.experiment_data import PAIR_SHA256, formal_dev_pairs, formal_training_batches, read_splits, seed_for, text_advantages
from aligndit.rl.rewards import RewardScorer


def generate(source, scorer, pair, seeds, nfe, retain):
    condition = source.condition(pair)
    rows, endpoints = [], []
    for seed in seeds:
        endpoint, wave = source.rollout(condition, seed, nfe=nfe)
        if not wave.numel() or not torch.isfinite(wave).all() or not torch.isfinite(endpoint).all():
            raise FloatingPointError(f"Invalid AuK rollout for {pair['target_key']}")
        score = scorer.score(pair, wave)
        if not math.isfinite(score["reward"]):
            raise FloatingPointError(f"Invalid text reward for {pair['target_key']}")
        rows.append(dict(score, seed=seed))
        if retain:
            endpoints.append(endpoint.detach().cpu())
    group = {key: pair[key] for key in ("target_key", "target_text", "protocol", "reference_key")}
    group["candidates"] = rows
    return condition, endpoints, group


def collect_rollouts(source, scorer, jobs, nfe, retain, parallel=None):
    """Restore original batch order before advantages, gradient accumulation and dev reports."""
    if parallel is None or len(jobs) < 2:
        for pair, seeds in jobs:
            yield generate(source, scorer, pair, seeds, nfe, retain)
        return
    remote = list(range(1, len(jobs), 2))
    parallel.submit(source.model, [jobs[i] for i in remote], nfe=nfe, retain=retain)
    results = [None] * len(jobs)
    for i in range(0, len(jobs), 2):
        pair, seeds = jobs[i]
        cond, endpoints, group = generate(source, scorer, pair, seeds, nfe, retain)
        results[i] = (cond if retain else None, endpoints, group)
    for i, (endpoints, group) in zip(remote, parallel.collect(), strict=True):
        pair, seeds = jobs[i]
        if (group["target_key"] != pair["target_key"] or group["reference_key"] != pair["reference_key"]
                or group["protocol"] != pair["protocol"] or [c["seed"] for c in group["candidates"]] != seeds
                or len(endpoints) != (len(seeds) if retain else 0)):
            raise ValueError("Auxiliary rollout does not match the requested condition and seeds")
        results[i] = (source.condition(pair) if retain else None, endpoints, group)
    yield from results


def metrics(rows):
    edits = sum(c["edits"] for c in rows)
    words = sum(c["words"] for c in rows)
    return {"corpus_wer_pct": 100 * edits / words, "edits": edits, "words": words,
            **{name: sum(c[name] for c in rows) for name in ("substitutions", "deletions", "insertions")},
            **{name: sum(c[name] for c in rows) / len(rows) for name in ("q", "reward")}}


@torch.no_grad()
def evaluate(args, source, scorer, model, dev, step, writer, parallel=None):
    path = args.output / "dev" / f"step_{step:06d}.json"
    if path.exists():
        report = json.loads(path.read_text())
    else:
        online, source.model = source.model, model
        groups = []
        try:
            # Chunk long dev runs to bound buffering and report live progress.
            for i in range(0, len(dev), 64):
                jobs = [(pair, [0]) for pair in dev[i:i+64]]
                groups.extend(group for _, _, group in collect_rollouts(source, scorer, jobs, args.nfe, False, parallel))
                print(f"dev step={step} conditions={len(groups)}/{len(dev)}", flush=True)
        finally:
            source.model = online
        stats = {p: metrics([g["candidates"][0] for g in groups if g["protocol"] == p]) for p in ("s1", "s2")}
        report = {"step": step, "seed": 0, "protocol_metrics": stats, "groups": groups}
        atomic_json(path, report)
    stats = report["protocol_metrics"]
    mean_wer = (stats["s1"]["corpus_wer_pct"] + stats["s2"]["corpus_wer_pct"]) / 2
    for p in stats:
        for name, value in stats[p].items():
            writer.add_scalar(f"dev/{p}/{name}", value, step)
    writer.add_scalar("dev/mean_wer_pct", mean_wer, step)
    writer.flush()
    best = args.output / "best_dev.json"
    if not best.exists() or mean_wer < json.loads(best.read_text())["mean_wer_pct"]:
        checkpoint = args.checkpoint if step == 0 else args.output / "checkpoints" / f"model_{BASE_UPDATE+step}.pt"
        atomic_json(best, {"rl_step": step, "checkpoint": str(checkpoint), "mean_wer_pct": mean_wer, "metrics": stats})
    print(f"dev RL step={step} paired mean WER={mean_wer:.4f}%", flush=True)



def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


@torch.no_grad()
def update_ema(ema, model, decay):
    for avg, current in zip(ema.parameters(), model.parameters(), strict=True):
        if current.requires_grad:
            avg.lerp_(current, 1.0 - decay)
    for avg, current in zip(ema.buffers(), model.buffers(), strict=True):
        avg.copy_(current)


def save_checkpoint(output, model, ema, optimizer, step, *, recovery_slot=None):
    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)
    step_total = BASE_UPDATE + step
    ema_state = {"ema_model." + key: value for key, value in ema.state_dict().items()}
    ema_state.update(initted=torch.tensor(True), step=torch.tensor(step))
    state = {"ema_model_state_dict": ema_state, "model_state_dict": model.state_dict(),
             "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": {}, "update": step_total}
    name = f"model_{step_total}.pt" if recovery_slot is None else f"recovery_{recovery_slot}.pt"
    file = folder / name
    tmp = file.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, file)
    atomic_json(output / "latest.json", {"rl_step": step, "checkpoint": str(file.relative_to(output))})
    print(f"checkpoint {file}", flush=True)


def restore(output, model, ema, optimizer):
    latest = output / "latest.json"
    if not latest.exists():
        return 0
    marker = json.loads(latest.read_text())
    ckpt = torch.load(output / marker["checkpoint"], map_location="cpu", mmap=True, weights_only=True)
    step = marker["rl_step"]
    if ckpt["update"] != BASE_UPDATE + step:
        raise RuntimeError("Inconsistent checkpoint marker")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    ema.load_state_dict({k.removeprefix("ema_model."): v for k, v in ckpt["ema_model_state_dict"].items()
                         if k.startswith("ema_model.")}, strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return step


def train(args, source, scorer, pairs, dev, parallel=None):
    reference = copy.deepcopy(source.model).eval().requires_grad_(False)
    ema = copy.deepcopy(reference)
    params = [p for p in source.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    start = restore(args.output, source.model, ema, optimizer)
    print(f"Restored RL step {start}.", flush=True)
    batches = formal_training_batches(pairs, args.batch_conditions, args.same_conditions, args.seed)
    batches = itertools.islice(batches, start, args.steps)
    with SummaryWriter(str(args.output / "events"), purge_step=start+1 if start else None) as writer:
        def evaluate_saved(step):
            evaluate(args, source, scorer, reference, dev, 0, writer, parallel)
            evaluate(args, source, scorer, ema, dev, step, writer, parallel)

        if args.eval_every and start and (start % args.eval_every == 0 or start == args.steps):
            evaluate_saved(start)
        for step, batch in enumerate(batches, start + 1):
            began = time.monotonic()
            groups, inputs = [], []
            jobs = [(pair, [seed_for(args.seed, "train", step, pair["target_key"], g) for g in range(args.group)])
                    for pair in batch]
            for condition, endpoints, group in collect_rollouts(source, scorer, jobs, args.nfe, True, parallel):
                groups.append(group)
                inputs.append((condition, endpoints))
            rollout_seconds = time.monotonic() - began
            rewards = [[c["reward"] for c in g["candidates"]] for g in groups]
            edits = [[c["edits"] for c in g["candidates"]] for g in groups]
            advantages = text_advantages(rewards, edits)
            total = len(batch) * args.group
            optimizer.zero_grad(set_to_none=True)
            means = dict(policy=0.0, fm=0.0, reference_velocity=0.0)
            for b, (condition, endpoints) in enumerate(inputs):
                for g, endpoint in enumerate(endpoints):
                    advantage = advantages[b, g].item()
                    groups[b]["candidates"][g]["advantage"] = advantage
                    noise = seed_for(args.seed, "renoise", step, groups[b]["target_key"], g)
                    fm, drift = source.loss(endpoint, condition, reference, seed=noise, k=args.mc)
                    policy = advantage * fm
                    loss = (policy + args.beta * drift) / total
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError(f"Nonfinite AWM objective at step {step}")
                    loss.backward()
                    for key, value in (("policy", policy), ("fm", fm), ("reference_velocity", drift)):
                        means[key] += value.detach().item() / total
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            if norm > 0:
                optimizer.step()
                update_ema(ema, source.model, args.ema_decay)
            means["total"] = means["policy"] + args.beta * means["reference_velocity"]
            stats = metrics([c for group in groups for c in group["candidates"]])
            stats.update(active_groups=(advantages.abs().amax(1) > 0).sum().item(),
                         all_correct_groups=sum(all(e == 0 for e in row) for row in edits),
                         gradient_norm=norm, rollout_seconds=rollout_seconds, step_seconds=time.monotonic()-began)
            for key, value in means.items():
                writer.add_scalar("loss/" + key, value, step)
            for key, value in stats.items():
                writer.add_scalar("rollout/" + key, value, step)
            atomic_json(args.output / "train" / f"step_{step:06d}.json",
                        {"rl_step": step, "groups": groups, "loss": means, "stats": stats})
            writer.flush()
            print(f"RL {step}/{args.steps} active={stats['active_groups']}/{len(batch)} "
                  f"grad={norm:.6g} sample_WER={stats['corpus_wer_pct']:.3f}% seconds={stats['step_seconds']:.1f}",
                  flush=True)
            due_dev = args.eval_every and (step % args.eval_every == 0 or step == args.steps)
            if step == 1 or step % args.save_every == 0 or due_dev or step == args.steps:
                save_checkpoint(args.output, source.model, ema, optimizer, step)
            elif step % args.recovery_every == 0:
                save_checkpoint(args.output, source.model, ema, optimizer, step,
                                recovery_slot=(step // args.recovery_every) % 2)
            if due_dev:
                evaluate_saved(step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--policy-device", default="cuda:0")
    p.add_argument("--reward-device", default="cuda:1")
    p.add_argument("--rollout-policy-device", help="Extra GPU for a synchronized policy replica")
    p.add_argument("--rollout-reward-device", help="GPU for the extra frozen Whisper worker")
    for flag, default in (("steps", 1000), ("batch-conditions", 8), ("same-conditions", 4), ("group", 4),
                          ("mc", 2), ("nfe", 32), ("dev-conditions", 256), ("eval-every", 250),
                          ("save-every", 250), ("recovery-every", 25), ("seed", 666)):
        p.add_argument("--" + flag, type=int, default=default)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.95)
    args = p.parse_args()
    if bool(args.rollout_policy_device) != bool(args.rollout_reward_device):
        p.error("Supply both auxiliary rollout devices")
    if args.rollout_policy_device and torch.device(args.policy_device) == torch.device(args.rollout_policy_device):
        p.error("The policy replicas must use separate GPUs")
    if (min(args.steps, args.batch_conditions, args.mc, args.nfe, args.save_every, args.recovery_every,
            args.dev_conditions) < 1 or args.group < 2 or args.eval_every < 0
            or not 0 <= args.same_conditions <= args.batch_conditions or not 0 <= args.ema_decay < 1
            or not (args.lr > 0 and args.beta >= 0)):
        p.error("Invalid AWM parameters")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.checkpoint = (args.checkpoint or default_checkpoint(args.data_root)).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    pairs, dev = read_splits(args.data_root)
    # Execution topology can change at a checkpoint. Every training hyperparameter stays pinned.
    topology = {k: getattr(args, k) for k in ("policy_device", "reward_device", "rollout_policy_device", "rollout_reward_device")}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("rollout_policy_device", "rollout_reward_device")}
    config.update(pair_sha256=PAIR_SHA256, rl_train=len(pairs), rl_dev=len(dev),
                  base_update=BASE_UPDATE, base_sha256=CHECKPOINT_SHA256, s2_conditioning=S2_TEXT_CONDITIONING,
                  reward="-E+0.25*exp(-mean_slot_nll)", advantage_std_floor=0.5, mask_all_perfect=True)
    config_path = args.output / "run_config.json"
    if config_path.exists():
        prior = json.loads(config_path.read_text())
        if args.steps >= prior["steps"]:
            prior["steps"] = args.steps
        if prior != config:
            raise ValueError("Existing run uses different settings")
    rl_dir = Path(__file__).resolve().parent
    inputs = [*sorted(rl_dir.glob("*.py")), rl_dir.parent / "config/finetune_grid.yaml",
              rl_dir.parent / "model/cfm_vt.py", rl_dir.parent / "model/backbone/dit_vt_mm.py",
              rl_dir.parent / "script/eval/grid_eval_inputs.py", rl_dir.parent / "script/eval/grid_s1_common.py"]
    inputs.extend(sorted((rl_dir.parent / "rl_parallel").glob("*.py")))
    hashes = {str(path.relative_to(rl_dir.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in inputs}
    stamp = args.output / "source_hashes.json"
    if stamp.exists():
        prior_hashes = json.loads(stamp.read_text())
        if prior_hashes != hashes:
            # Permit exactly the audited serial -> parallel implementation upgrade at a recovery point.
            approved = json.loads((rl_dir.parent / "rl_parallel/source_transition.json").read_text())
            if (not args.rollout_policy_device or prior_hashes != approved["serial"] or hashes != approved["parallel"]
                    or not (args.output / "latest.json").is_file()):
                raise ValueError("Training or reward code differs from the saved run")
            atomic_json(args.output / "source_transition.json", {
                **approved, "recovery": json.loads((args.output / "latest.json").read_text()),
                "topology": topology,
            })
    atomic_json(stamp, hashes)
    atomic_json(config_path, config)
    dev = formal_dev_pairs(dev, args.dev_conditions, args.seed)
    atomic_json(args.output / "dev_targets.json", dev)
    print(json.dumps({**config, **topology}), flush=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    source = build_source(args.data_root, torch.device(args.policy_device), args.checkpoint)
    contract = args.checkpoint.with_name("speaker_training_contract.json").read_bytes()
    output = args.output / "checkpoints" / "speaker_training_contract.json"
    output.parent.mkdir(exist_ok=True)
    if output.exists() and output.read_bytes() != contract:
        raise ValueError("Checkpoint inference contract mismatch")
    tmp = output.with_suffix(".tmp")
    tmp.write_bytes(contract)
    os.replace(tmp, output)
    scorer = RewardScorer(args.data_root, args.output / "reward_cache", torch.device(args.reward_device))
    try:
        worker = nullcontext(None)
        if args.rollout_policy_device is not None:
            from aligndit.rl_parallel.worker import ParallelRollout
            worker = ParallelRollout(args, source.model, args.rollout_policy_device, args.rollout_reward_device)
        with worker as parallel:
            print(f"Rollout topology {topology}", flush=True)
            train(args, source, scorer, pairs, dev, parallel)
    finally:
        scorer.close()


if __name__ == "__main__":
    main()


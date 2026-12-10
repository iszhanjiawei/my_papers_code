"""Online AWM on the 834 verified GRID conditions with R = -E - B/3."""

import argparse
import copy
import fcntl
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl.awm_model import BASE_UPDATE, CHECKPOINT_SHA256, S2_TEXT_CONDITIONING, build_source, default_checkpoint
from aligndit.rl.experiment_data import PAIR_SHA256, formal_dev_pairs, read_splits, seed_for, text_advantages
from aligndit.rl.train_awm import atomic_json, collect_rollouts, restore, update_ema
from aligndit.rl_six.checkpoints import save_step
from aligndit.rl_six.data import DEFAULT_MANIFEST, FOCUS, MANIFEST_SHA256, read_conditions, training_batches
from aligndit.rl_six.parallel import SixWordRollout
from aligndit.rl_six.six_word_reward import SixWordRewardScorer


def metrics(rows):
    stats = {field: sum(c[field] for c in rows) for field in (
        "edits", "words", "substitutions", "deletions", "insertions", "focus_edits", "verified_focus_count",
    )}
    stats["corpus_wer_pct"] = 100 * stats["edits"] / stats["words"]
    stats["reward"] = sum(c["reward"] for c in rows) / len(rows)
    # All six target words are monitored even on dev, where B is disabled because real-ASR gates are absent.
    focus_total = focus_errors = 0
    for word in FOCUS:
        outcomes = [c["focus_correct"][word] for c in rows if word in c["focus_correct"]]
        errors = outcomes.count(False)
        stats[f"focus/{word}_count"] = len(outcomes)
        stats[f"focus/{word}_errors"] = errors
        if outcomes:
            stats[f"focus/{word}_error_pct"] = 100 * errors / len(outcomes)
        focus_total += len(outcomes)
        focus_errors += errors
    stats["focus/total_count"] = focus_total
    stats["focus/total_errors"] = focus_errors
    if focus_total:
        stats["focus/total_error_pct"] = 100 * focus_errors / focus_total
    return stats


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


def train(args, source, scorer, pairs, dev, parallel=None):
    reference = copy.deepcopy(source.model).eval().requires_grad_(False)
    ema = copy.deepcopy(reference)
    params = [p for p in source.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    start = restore(args.output, source.model, ema, optimizer)
    print(f"Restored RL step {start}.", flush=True)
    batches = training_batches(pairs, args.batch_conditions, args.same_conditions, args.seed)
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
            milestone = step == 1 or step % args.save_every == 0 or due_dev or step == args.steps
            if milestone or step % args.recovery_every == 0:
                save_step(args.output, source.model, ema, optimizer, step, milestone=bool(milestone),
                          recovery_slot=(step // args.recovery_every) % 2)
            if due_dev:
                evaluate_saved(step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--policy-device", default="cuda:0")
    p.add_argument("--reward-device", default="cuda:1")
    p.add_argument("--rollout-policy-device", default="cuda:2", help="Extra GPU for a synchronized policy replica")
    p.add_argument("--rollout-reward-device", default="cuda:3", help="GPU for the extra frozen Whisper worker")
    for flag, default in (("steps", 1000), ("batch-conditions", 8), ("same-conditions", 4), ("group", 4),
                          ("mc", 2), ("nfe", 32), ("dev-conditions", 256), ("eval-every", 250),
                          ("save-every", 250), ("recovery-every", 25), ("seed", 666)):
        p.add_argument("--" + flag, type=int, default=default)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.95)
    args = p.parse_args()
    devices = [torch.device(name) for name in (args.policy_device, args.reward_device,
                                               args.rollout_policy_device, args.rollout_reward_device)]
    if len(set(devices)) != 4 or any(d.type != "cuda" or d.index is None for d in devices):
        p.error("Specify four distinct CUDA devices for policy and reward on both rollout replicas")
    if (min(args.steps, args.batch_conditions, args.mc, args.nfe, args.save_every, args.recovery_every,
            args.dev_conditions) < 1 or args.group < 2 or args.eval_every < 0
            or not 0 <= args.same_conditions <= args.batch_conditions or not 0 <= args.ema_decay < 1
            or not (args.lr > 0 and args.beta >= 0)):
        p.error("Invalid AWM parameters")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.manifest = args.manifest.resolve(strict=True)
    args.checkpoint = (args.checkpoint or default_checkpoint(args.data_root)).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    train_pool, dev = read_splits(args.data_root)
    pairs = read_conditions(args.manifest, train_pool)
    # Execution topology can change at a checkpoint. Every training hyperparameter stays pinned.
    topology = {k: getattr(args, k) for k in ("policy_device", "reward_device", "rollout_policy_device", "rollout_reward_device")}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("rollout_policy_device", "rollout_reward_device")}
    config.update(pair_sha256=PAIR_SHA256, rl_train=len(pairs), rl_train_pool=len(train_pool), rl_dev=len(dev),
                  focus_manifest_sha256=MANIFEST_SHA256, focus_words=list(FOCUS),
                  base_update=BASE_UPDATE, base_sha256=CHECKPOINT_SHA256, s2_conditioning=S2_TEXT_CONDITIONING,
                  reward="-E-B/3", focus_gate="focus_words_checked_on_real", advantage_std_floor=0.5, mask_all_perfect=True)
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
    inputs.extend(sorted((rl_dir.parent / "rl").glob("*.py")))
    hashes = {str(path.relative_to(rl_dir.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in inputs}
    stamp = args.output / "source_hashes.json"
    if stamp.exists() and json.loads(stamp.read_text()) != hashes:
        raise ValueError("Training or reward code differs from this six-word run")
    atomic_json(stamp, hashes)
    atomic_json(config_path, config)
    dev = [dict(p, focus_words_checked_on_real=[]) for p in formal_dev_pairs(dev, args.dev_conditions, args.seed)]
    atomic_json(args.output / "dev_targets.json", dev)
    print(json.dumps({**config, **topology}), flush=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(torch.device(args.policy_device))
    source = build_source(args.data_root, torch.device(args.policy_device), args.checkpoint)
    contract = args.checkpoint.with_name("speaker_training_contract.json").read_bytes()
    output = args.output / "checkpoints" / "speaker_training_contract.json"
    output.parent.mkdir(exist_ok=True)
    if output.exists() and output.read_bytes() != contract:
        raise ValueError("Checkpoint inference contract mismatch")
    tmp = output.with_suffix(".tmp")
    tmp.write_bytes(contract)
    os.replace(tmp, output)
    scorer = SixWordRewardScorer(args.data_root, args.output / "reward_cache", torch.device(args.reward_device))
    try:
        with SixWordRollout(args, source.model) as parallel:
            print(f"Rollout topology {topology}", flush=True)
            train(args, source, scorer, pairs, dev, parallel)
    finally:
        scorer.close()


if __name__ == "__main__":
    main()


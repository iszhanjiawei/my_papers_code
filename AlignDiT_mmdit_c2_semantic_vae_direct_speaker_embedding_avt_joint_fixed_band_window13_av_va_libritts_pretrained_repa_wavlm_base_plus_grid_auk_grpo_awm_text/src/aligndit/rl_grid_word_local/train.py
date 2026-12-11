"""Four-GPU GRID AWM with broad online sampling and optional word-local updates."""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl.awm_model import BASE_UPDATE, CHECKPOINT_SHA256, S2_TEXT_CONDITIONING, build_source, default_checkpoint
from aligndit.rl.experiment_data import PAIR_SHA256, formal_dev_pairs, read_splits, seed_for
from aligndit.rl.train_awm import restore, update_ema
from aligndit.rl_grid_word_local.data import OnlineConditionSampler, load_word_spans
from aligndit.rl_grid_word_local.objective import group_advantages, loss_terms
from aligndit.rl_six.checkpoints import save_step
from aligndit.rl_grid_word_local.scorer import WordTimeLanePool, WordTimeScorer
from aligndit.rl_six.train import metrics
from aligndit.rl_six_fourlane.parallel import collect_rollouts
from aligndit.rl_six_fourlane.train import evaluate


def publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_contract(args, pairs, dev, spans):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        experiment="grid_sentence_and_word_local_awm", base_update=BASE_UPDATE, base_sha256=CHECKPOINT_SHA256,
        pair_sha256=PAIR_SHA256, rl_train_pool=len(pairs), rl_dev=len(dev), s2_conditioning=S2_TEXT_CONDITIONING,
        reward="-word_edits", advantage_std_floor=0.5, optimizer_device=args.devices[0],
        rollout_lanes=len(args.devices), scorer_placement="same_device_as_each_lane", batch_conditions=8,
        new_conditions=6, recent_hard_conditions=2, conditions_per_setting=4,
        word_spans_sha256=hashlib.sha256(json.dumps(spans, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    )
    config_path = args.output / "run_config.json"
    if config_path.exists():
        previous = read(config_path)
        if args.steps >= previous["steps"]:
            previous["steps"] = args.steps
        if previous != config:
            raise ValueError("Existing output directory has different training settings")
    elif (args.output / "latest.json").exists():
        raise ValueError("Cannot restore a checkpoint without its run configuration")

    root = Path(__file__).resolve().parents[1]
    sources = [root / path for path in (
        "config/finetune_grid.yaml", "model/cfm_vt.py", "model/backbone/dit_vt_mm.py",
        "script/eval/grid_eval_inputs.py", "script/eval/grid_s1_common.py",
    )]
    sources.extend(root / "rl_grid_word_local" / name for name in (
        "data.py", "objective.py", "scorer.py", "acoustic_timing.py", "train.py",
    ))
    for package in ("rl_six_fourlane", "rl_six", "rl_parallel", "rl"):
        sources.extend(sorted((root / package).glob("*.py")))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    stamp = args.output / "source_hashes.json"
    if stamp.exists() and read(stamp) != hashes:
        raise ValueError("Training code differs from the saved run")
    publish(stamp, hashes)
    publish(config_path, config)

    contract = args.checkpoint.with_name("speaker_training_contract.json").read_bytes()
    path = args.output / "checkpoints" / "speaker_training_contract.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.read_bytes() != contract:
        raise ValueError("Checkpoint speaker contract mismatch")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(contract)
    os.replace(tmp, path)
    print(json.dumps(config), flush=True)


def update_batch(args, source, scorer, reference, ema, optimizer, params, batch, parallel, step):
    began = time.monotonic()
    jobs = []
    for pair in batch:
        # The six-word scorer records ordinary WER and diagnostic word counts.
        # An empty gate makes its scalar reward exactly -E for all six GRID slots.
        pair = dict(pair, focus_words_checked_on_real=[], measure_word_times=args.local_weight > 0)
        seeds = [seed_for(args.seed, "train", step, pair["target_key"], j) for j in range(args.group)]
        jobs.append((pair, seeds))
    rows = list(collect_rollouts(source, scorer, jobs, args.nfe, True, parallel))
    rollout_seconds = time.monotonic() - began
    optimizer.zero_grad(set_to_none=True)
    total = len(batch) * args.group
    means = dict(policy=0.0, sentence=0.0, local=0.0, fm=0.0, reference_velocity=0.0)
    groups = []
    active = local_active = all_correct = new = 0
    best_edits = words_per_group = 0
    for pair, (condition, endpoints, group) in zip(batch, rows, strict=True):
        if group["target_key"] != pair["target_key"] or len(endpoints) != args.group:
            raise RuntimeError("Candidate order or group size mismatch")
        candidates = group["candidates"]
        if any(c["reward"] != -c["edits"] for c in candidates):
            raise ValueError("The sentence reward must equal minus word edits")
        sentence_adv, local_adv, diagnostics = group_advantages(
            pair["target_text"], candidates, pair["word_spans"], condition.target_frames,
            local_weight=args.local_weight,
        )
        group.update(sampling_source=pair["sampling_source"], word_spans=pair["word_spans"], local=diagnostics)
        groups.append(group)
        new += int(pair["sampling_source"] == "new")
        active += int(sentence_adv.any().item())
        local_active += int(local_adv.any().item())
        all_correct += int(all(c["edits"] == 0 for c in candidates))
        best_edits += min(c["edits"] for c in candidates)
        words_per_group += candidates[0]["words"]
        for j, (candidate, endpoint) in enumerate(zip(candidates, endpoints, strict=True)):
            advantage = sentence_adv[j].item()
            candidate.update(advantage=advantage, local_frames=int(local_adv[j].count_nonzero().item()))
            noise = seed_for(args.seed, "renoise", step, group["target_key"], j)
            fm, local, drift = loss_terms(
                source, endpoint, condition, reference, seed=noise, k=args.mc, frame_advantage=local_adv[j],
            )
            sentence = advantage * fm
            policy = sentence + local
            loss = (policy + args.beta * drift) / total
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite AWM objective at step {step}")
            loss.backward()
            for key, value in (("policy", policy), ("sentence", sentence), ("local", local),
                               ("fm", fm), ("reference_velocity", drift)):
                means[key] += value.detach().item() / total
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if norm > 0:
        optimizer.step()
        update_ema(ema, source.model, args.ema_decay)
    means["total"] = means["policy"] + args.beta * means["reference_velocity"]
    stats = metrics([c for g in groups for c in g["candidates"]])
    stats.update(active_groups=active, local_active_groups=local_active, all_correct_groups=all_correct,
                 new_conditions=new, hard_conditions=len(groups)-new,
                 best_of_group_wer_pct=100 * best_edits / words_per_group, gradient_norm=norm,
                 rollout_seconds=rollout_seconds, step_seconds=time.monotonic()-began)
    for key in ("mixed_slots", "timed_windows", "reliable_windows", "active_local_slots", "active_local_windows"):
        stats[key] = sum(group["local"][key] for group in groups)
    return groups, means, stats


def next_conditions(args, sampler, step):
    batch = sampler.next_batch()
    if args.matched_batches is None or step > args.matched_steps:
        return batch, None
    path = args.matched_batches / "train" / f"step_{step:06d}.json"
    record = read(path)
    schedule = record["groups"]
    keys = ("target_key", "protocol", "reference_key", "sampling_source", "target_text")
    if (record["rl_step"] != step or len(batch) != len(schedule)
            or any(any(a[k] != b[k] for k in keys) for a, b in zip(batch, schedule))):
        raise ValueError(f"Paired control sampling differs from saved conditions in {path}")
    return batch, schedule


def observe_conditions(args, sampler, step, observed, schedule):
    # Use the paired arm's historical difficulty only to reproduce its schedule.
    # All gradients and dev metrics are computed on this run's own fresh rollouts.
    sampler.observe(observed if schedule is None else schedule)
    if schedule is not None and step == args.matched_steps:
        start = max(1, step - sampler.hard_window + 1)
        history = ((i, read(args.output / "train" / f"step_{i:06d}.json")["groups"])
                   for i in range(start, step + 1))
        sampler.reset_hard_history(history)


def train(args, source, scorer, sampler, dev, parallel):
    reference = copy.deepcopy(source.model).eval().requires_grad_(False)
    ema = copy.deepcopy(reference)
    params = [p for p in source.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    start = restore(args.output, source.model, ema, optimizer)
    for step in range(1, start + 1):
        report = read(args.output / "train" / f"step_{step:06d}.json")
        if report["rl_step"] != step:
            raise ValueError(f"Sampler replay has the wrong step at {step}")
        batch, schedule = next_conditions(args, sampler, step)
        rows = report["groups"]
        if (len(rows) != len(batch) or any(
                (pair["target_key"], pair["protocol"], pair["sampling_source"]) !=
                (group["target_key"], group["protocol"], group["sampling_source"])
                for pair, group in zip(batch, rows))):
            raise ValueError(f"Saved conditions no longer match the sampler at step {step}")
        observe_conditions(args, sampler, step, rows, schedule)
    print(f"Restored RL step {start}.", flush=True)
    with SummaryWriter(str(args.output / "events"), purge_step=start+1 if start else None) as writer:
        def evaluate_saved(step):
            evaluate(args, source, scorer, reference, dev, 0, writer, parallel)
            evaluate(args, source, scorer, ema, dev, step, writer, parallel)

        if args.eval_every and start and (start % args.eval_every == 0 or start == args.steps):
            evaluate_saved(start)
        for step in range(start + 1, args.steps + 1):
            batch, schedule = next_conditions(args, sampler, step)
            groups, means, stats = update_batch(
                args, source, scorer, reference, ema, optimizer, params, batch, parallel, step,
            )
            publish(args.output / "train" / f"step_{step:06d}.json",
                    {"rl_step": step, "groups": groups, "loss": means, "stats": stats})
            observe_conditions(args, sampler, step, groups, schedule)
            for k, v in means.items():
                writer.add_scalar("loss/" + k, v, step)
            for k, v in stats.items():
                writer.add_scalar("rollout/" + k, v, step)
            writer.flush()
            print(f"RL {step}/{args.steps} new={stats['new_conditions']} hard={stats['hard_conditions']} "
                  f"sentence_active={stats['active_groups']}/8 local_active={stats['local_active_groups']}/8 "
                  f"grad={stats['gradient_norm']:.6g} sample_WER={stats['corpus_wer_pct']:.3f}% "
                  f"seconds={stats['step_seconds']:.1f}", flush=True)
            due_dev = args.eval_every and (step % args.eval_every == 0 or step == args.steps)
            milestone = step == 1 or step % args.save_every == 0 or due_dev or step == args.steps
            if milestone or step % args.recovery_every == 0:
                save_step(args.output, source.model, ema, optimizer, step, milestone=bool(milestone),
                          recovery_slot=(step // args.recovery_every) % 2)
            if due_dev:
                evaluate_saved(step)


def run(args):
    train_pool, heldout = read_splits(args.data_root)
    spans = load_word_spans(args.data_root, train_pool, align_root=args.align_root)
    sampler = OnlineConditionSampler(train_pool, spans, args.seed)
    write_contract(args, train_pool, heldout, spans)
    dev = [dict(p, focus_words_checked_on_real=[], measure_word_times=False)
           for p in formal_dev_pairs(heldout, args.dev_conditions, args.seed)]
    publish(args.output / "dev_targets.json", dev)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.devices[0])
    torch.cuda.set_device(device)
    source = build_source(args.data_root, device, args.checkpoint)
    scorer = WordTimeScorer(args.data_root, args.output / "reward_cache", device)
    try:
        with WordTimeLanePool(args, source.model) as parallel:
            train(args, source, scorer, sampler, dev, parallel)
    finally:
        scorer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    parser.add_argument("--align-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--matched-batches", type=Path,
                        help="Counterpart run whose condition schedule to reproduce for the paired pilot")
    parser.add_argument("--matched-steps", type=int, default=500)
    parser.add_argument("--devices", nargs=4, default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    for name, default in (("steps", 1000), ("group", 4), ("mc", 2), ("nfe", 32), ("dev-conditions", 256),
                          ("eval-every", 250), ("save-every", 250), ("recovery-every", 25), ("seed", 666)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.95)
    parser.add_argument("--local-weight", type=float, default=0.5)
    args = parser.parse_args()
    devices = [torch.device(name) for name in args.devices]
    if len(set(devices)) != 4 or any(d.type != "cuda" or d.index is None for d in devices):
        parser.error("Four distinct CUDA devices are required")
    if (min(args.steps, args.mc, args.nfe, args.dev_conditions, args.save_every, args.recovery_every) < 1
            or args.group < 2 or args.eval_every < 0 or not 0 <= args.ema_decay < 1
            or not all(map(math.isfinite, (args.lr, args.beta, args.local_weight)))
            or args.lr <= 0 or min(args.beta, args.local_weight) < 0):
        parser.error("Invalid AWM training parameters")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve(strict=True)
    if args.matched_batches is not None:
        args.matched_batches = args.matched_batches.resolve(strict=True)
        if args.matched_batches == args.output or args.matched_steps < 1:
            parser.error("Paired schedule must be from a different run and have positive length")
        original = read(args.matched_batches / "run_config.json")
        if (original.get("experiment") != "grid_sentence_and_word_local_awm"
                or any(original[k] != getattr(args, k) for k in ("seed", "group", "nfe"))):
            parser.error("Matched run has incompatible conditions or sampling settings")
    if args.align_root:
        args.align_root = args.align_root.resolve(strict=True)
    args.checkpoint = (args.checkpoint or default_checkpoint(args.data_root)).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

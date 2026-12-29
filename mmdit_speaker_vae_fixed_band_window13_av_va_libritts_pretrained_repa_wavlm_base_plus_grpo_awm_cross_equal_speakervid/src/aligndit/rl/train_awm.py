"""Online endpoint AWM with a single global optimizer update per rollout batch."""

import argparse
import copy
import fcntl
import hashlib
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl.experiment_data import (
    PAIR_SHA256, REWARDS, formal_dev_pairs, formal_training_batches,
    read_splits, relative_advantages, seed_for, stratified_sample,
)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def generate(source, scorer, pair, count, seeds, nfe, keep_endpoints, wav_dir=None):
    import soundfile as sf

    condition = source.condition(pair)
    rows, endpoints = [], []
    first = None
    if wav_dir is not None:
        wav_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        seed = seed_for(*seeds, pair["target_key"], i)
        endpoint, wave = source.rollout(condition, seed, nfe=nfe)
        if not torch.isfinite(endpoint).all() or not torch.isfinite(wave).all() or not wave.numel():
            raise FloatingPointError(f"Invalid rollout at {pair['target_key']}/{i}")
        if first is None:
            first = endpoint.detach().cpu()
        elif torch.equal(first, endpoint.detach().cpu()):
            raise RuntimeError(f"Identical endpoints for distinct initial noise at {pair['target_key']}/{i}")
        silent = wave.abs().max().item() < 1e-6
        if silent:
            reward = dict(text=0.0, sync=-1.0, spk=-1.0, emo=-1.0)
            from aligndit.rl.reward_worker import normalized_word_count
            words = normalized_word_count(pair["target_text"])
            counts = {"edits": words, "words": words}
        else:
            reward = scorer.score(pair, wave)
            counts = scorer.last_wer_counts
        reward = {name: float(reward[name]) for name in REWARDS}
        if not all(math.isfinite(value) for value in reward.values()):
            raise FloatingPointError(f"Invalid score at {pair['target_key']}/{i}: {reward}")
        if wav_dir is not None:
            sf.write(wav_dir / f"candidate_{i:02d}.wav", wave.numpy(), 16000, subtype="PCM_16")
        rows.append({"candidate": i, "seed": seed, "silent": silent, "reward": reward, "wer": counts})
        if keep_endpoints:
            endpoints.append(endpoint.detach().cpu())
    group = {"target_key": pair["target_key"], "reference_key": pair["reference_key"], "candidates": rows}
    if "protocol" in pair:
        group["protocol"] = pair["protocol"]
    if "ref_regime" in pair:
        group["ref_regime"] = pair["ref_regime"]
    return condition, endpoints, group


def matrix(groups):
    return [[[c["reward"][r] for r in REWARDS] for c in group["candidates"]] for group in groups]


def pilot(args, source, scorer, pairs, writer):
    output = args.output / "pilot"
    groups = []
    selected = stratified_sample(pairs, args.pilot_conditions, seed_for(args.seed, "pilot"))
    for index, pair in enumerate(selected):
        group_dir = output / f"group_{index:04d}"
        file = group_dir / "scores.json"
        if file.exists():
            group = json.loads(file.read_text())
            if group["target_key"] != pair["target_key"] or len(group["candidates"]) != args.pilot_group:
                raise ValueError(f"Incompatible saved pilot group {file}")
        else:
            _, _, group = generate(source, scorer, pair, args.pilot_group, (args.seed, "pilot"), args.nfe, False, group_dir)
            atomic_json(file, group)
        groups.append(group)
        scores = torch.tensor(matrix([group]), dtype=torch.float64)[0]
        for j, name in enumerate(REWARDS):
            writer.add_scalar(f"pilot/{name}_mean", scores[:, j].mean().item(), index + 1)
            writer.add_scalar(f"pilot/{name}_std", scores[:, j].std(unbiased=False).item(), index + 1)
        writer.flush()
        print(f"pilot {index+1}/{len(selected)} {group['target_key']}", flush=True)
    raw = torch.tensor(matrix(groups), dtype=torch.float64)
    _, fused, diagnostics = relative_advantages(raw, args.weights, normalization=args.normalization)
    best = raw[torch.arange(raw.shape[0]), fused.argmax(1)]
    summary = {"conditions": len(groups), "candidates_per_condition": args.pilot_group, "group_diagnostics": diagnostics}
    for j, name in enumerate(REWARDS):
        summary[name] = {"first": raw[:, 0, j].mean().item(), "fused_best": best[:, j].mean().item(),
                         "objective_oracle": raw[:, :, j].amax(1).mean().item()}
    atomic_json(output / "summary.json", summary)
    print("Pilot summary", json.dumps(summary), flush=True)
    return summary


def dev_metrics(records):
    values = torch.tensor(matrix(records), dtype=torch.float64).mean((0, 1))
    stats = {key: values[j].item() for j, key in enumerate(REWARDS)}
    counts = [group["candidates"][0]["wer"] for group in records]
    stats["corpus_wer_pct"] = 100 * sum(row["edits"] for row in counts) / sum(row["words"] for row in counts)
    return stats


def evaluate_dev(args, source, scorer, dev, step, writer, ema, *, sampling_seed=None):
    path = args.output / "dev" / f"step_{step:06d}.json"
    sampling_seed = args.seed if sampling_seed is None else sampling_seed
    records = []
    online = source.model
    source.model = ema
    try:
        for pair in dev:
            _, _, group = generate(source, scorer, pair, 1, (sampling_seed, "dev"), args.nfe, False)
            records.append(group)
            if len(records) % 64 == 0:
                print(f"dev EMA step={step} conditions={len(records)}/{len(dev)}", flush=True)
    finally:
        source.model = online
    report = {"rl_step": step, "policy": "ema", "records": records}
    if "ref_regime" in records[0]:
        metrics = {tag: dev_metrics([g for g in records if g["ref_regime"] == tag])
                   for tag in ("short", "standard")}
        report.update(sampling_seed=sampling_seed, regime_metrics=metrics)
        scalars = {f"{tag}/{name}": value for tag, stats in metrics.items() for name, value in stats.items()}
    elif "protocol" in records[0]:
        metrics = {protocol: dev_metrics([g for g in records if g["protocol"] == protocol])
                   for protocol in ("s1", "s2")}
        report.update(sampling_seed=sampling_seed, protocol_metrics=metrics)
        scalars = {f"{protocol}/{name}": value for protocol, stats in metrics.items() for name, value in stats.items()}
    else:
        scalars = dev_metrics(records)
        report["reward_means"] = scalars
    atomic_json(path, report)
    if writer is not None:
        for name, value in scalars.items():
            writer.add_scalar(f"dev/{name}", value, step)
        writer.flush()
    print(f"dev EMA step={step}", scalars, flush=True)
    return report


@torch.no_grad()
def update_ema(ema, model, decay):
    for avg, current in zip(ema.parameters(), model.parameters(), strict=True):
        if current.requires_grad:
            avg.lerp_(current.to(avg.device), 1.0 - decay)
    for avg, current in zip(ema.buffers(), model.buffers(), strict=True):
        avg.copy_(current)


def save_checkpoint(output, model, ema, optimizer, step, *, recovery_slot=None):
    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)
    step_total = 150000 + step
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
    if ckpt["update"] != 150000 + step:
        raise RuntimeError("Inconsistent checkpoint marker")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    ema.load_state_dict({k.removeprefix("ema_model."): v for k, v in ckpt["ema_model_state_dict"].items()
                         if k.startswith("ema_model.")}, strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return step


def train(args, source, scorer, pairs, dev):
    reference = copy.deepcopy(source.model).eval().requires_grad_(False)
    # Keep the evaluation EMA off the policy GPU between development evaluations.
    ema = copy.deepcopy(reference).cpu()
    params = [param for param in source.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    start = restore(args.output, source.model, ema, optimizer)
    # The frozen reference is cloned before restoring the online and EMA states:
    # step-zero dev scores always represent the original 150k model.
    def evaluate_saved(step, writer):
        if args.formal and not (args.output / "dev/step_000000.json").exists():
            evaluate_dev(args, source, scorer, dev, 0, writer, reference)
        if not (args.output / "dev" / f"step_{step:06d}.json").exists():
            try:
                evaluate_dev(args, source, scorer, dev, step, writer, ema.to(source.device))
            finally:
                ema.cpu()

    steps = range(start + 1, args.steps + 1)
    if getattr(args, "speakervid", False):
        batches = (pairs[i:i + 8] for i in range(start * 8, len(pairs), 8))
    elif getattr(args, "cross_equal", False):
        from aligndit.rl.cross_equal import balanced_batches
        batches = itertools.islice(balanced_batches(pairs, args.seed), start, args.steps)
    elif args.formal:
        all_batches = formal_training_batches(pairs, args.batch_conditions, args.same_conditions, args.seed)
        batches = itertools.islice(all_batches, start, args.steps)
    else:
        batches = (random.Random(seed_for(args.seed, "batch", step)).sample(pairs, args.batch_conditions)
                   for step in steps)
    with SummaryWriter(str(args.output / "events"), purge_step=start+1 if start else None) as writer:
        if args.eval_every and (not args.formal or (start and (start % args.eval_every == 0 or start == args.steps))):
            evaluate_saved(start, writer)
        for step, batch in zip(steps, batches):
            began = time.monotonic()
            groups, inputs = [], []
            for pair in batch:
                condition, endpoints, group = generate(source, scorer, pair, args.group, (args.seed, "train", step),
                                                       args.nfe, True)
                groups.append(group)
                inputs.append((condition, endpoints))
                if step == start + 1:
                    print(f"step={step} scored {len(groups)}/{len(batch)} conditions", flush=True)
            rollout_seconds = time.monotonic() - began
            advantages, fused, stats = relative_advantages(matrix(groups), args.weights, normalization=args.normalization)
            coefficients = advantages
            if args.objective == "best":
                winners = fused == fused.amax(1, keepdim=True)
                active = advantages.abs().amax(1, keepdim=True) > 0
                coefficients = active * winners * args.group / winners.sum(1, keepdim=True)
            total = args.group * len(batch)
            optimizer.zero_grad(set_to_none=True)
            means = {"policy": 0., "fm": 0., "reference_velocity": 0.}
            for b, (condition, endpoints) in enumerate(inputs):
                for g, endpoint in enumerate(endpoints):
                    fm, drift = source.loss(endpoint, condition, reference,
                                            seed_for(args.seed, "renoise", step, groups[b]["target_key"], g), args.mc)
                    policy = coefficients[b, g].item() * fm
                    loss = (policy + args.beta * drift) / total
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError(f"Non-finite AWM objective on step {step}")
                    loss.backward()
                    for key, value in (("policy", policy), ("fm", fm), ("reference_velocity", drift)):
                        means[key] += value.detach().float().item() / total
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            if norm > 0:
                optimizer.step()
                update_ema(ema, source.model, args.ema_decay)
            optimizer.zero_grad(set_to_none=True)
            means["total"] = means["policy"] + args.beta * means["reference_velocity"]
            stats.update({"gradient_norm": norm, "rollout_seconds": rollout_seconds, "step_seconds": time.monotonic()-began})
            for name, value in means.items():
                writer.add_scalar(f"loss/{name}", value, step)
            for name, value in stats.items():
                writer.add_scalar(f"rollout/{name}", value, step)
            for b, group in enumerate(groups):
                for g, candidate in enumerate(group["candidates"]):
                    candidate["advantage"] = advantages[b, g].item()
            atomic_json(args.output / "train" / f"step_{step:06d}.json",
                        {"step": step, "loss": means, "stats": stats, "groups": groups})
            writer.flush()
            print(f"step={step}/{args.steps} active={stats['active_groups']}/{len(batch)} grad={norm:.6g} loss={means} seconds={stats['step_seconds']:.1f}", flush=True)
            if step % args.save_every == 0 or step == 1 or step == args.steps:
                save_checkpoint(args.output, source.model, ema, optimizer, step)
            elif args.formal and step % args.recovery_every == 0:
                slot = (step // args.recovery_every) % 2
                save_checkpoint(args.output, source.model, ema, optimizer, step, recovery_slot=slot)
            if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
                evaluate_saved(step, writer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--policy-device", default="cuda:0")
    p.add_argument("--reward-device", default="cuda:1")
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--formal", action="store_true", help="Use a no-replacement training pass and paired S1/S2 dev")
    p.add_argument("--cross-equal", action="store_true", help="CelebV cross-speaker short/standard reference training")
    p.add_argument("--same-conditions", type=int, help="Same-utterance conditions in each formal batch (default 4)")
    p.add_argument("--pilot-conditions", type=int)
    p.add_argument("--pilot-group", type=int, default=8)
    p.add_argument("--batch-conditions", type=int, default=8)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--mc", type=int, default=2)
    p.add_argument("--nfe", type=int, default=32)
    p.add_argument("--steps", type=int)
    p.add_argument("--eval-every", type=int)
    p.add_argument("--dev-conditions", type=int)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--recovery-every", type=int, default=25, help="Formal rolling optimizer backup interval")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.95)
    p.add_argument("--normalization", choices=["batch", "raw", "group"], default="batch")
    p.add_argument("--objective", choices=["signed", "best"], default="signed")
    p.add_argument("--weights", type=float, nargs=4, metavar=REWARDS)
    p.add_argument("--speakervid", action="store_true", help="Mix half SpeakerVid in each prompt regime")
    args = p.parse_args()
    if args.weights is None:
        args.weights = [1.] * 4 if args.cross_equal else [2., 1., 1., 1.]
    if args.cross_equal:
        args.formal = True
        if args.same_conditions is None:
            args.same_conditions = 0
        if (args.weights != [1.] * 4 or args.same_conditions or args.batch_conditions != 8
                or args.pilot_conditions or args.dev_conditions not in (None, 256)
                or args.group != 4 or args.objective != "signed" or args.normalization != "batch"):
            p.error("--cross-equal requires 8 cross-speaker conditions, group 4, batch normalization and equal rewards")
    if args.same_conditions is not None and not args.formal:
        p.error("--same-conditions requires --formal")
    for key, legacy, formal in (("steps", 200, 1000), ("eval_every", 50, 250), ("dev_conditions", 16, 256),
                                ("pilot_conditions", 128, 0), ("same_conditions", 0, 4)):
        if getattr(args, key) is None:
            setattr(args, key, formal if args.formal else legacy)
    if not 0 <= args.same_conditions <= args.batch_conditions:
        p.error("--same-conditions must fit the condition batch")
    if min(args.steps, args.eval_every, args.pilot_conditions) < 0 or not (args.steps or args.pilot_conditions):
        p.error("Specify a nonempty pilot or training run")
    if min(args.group, args.pilot_group) < 2 or min(args.mc, args.nfe, args.save_every, args.recovery_every, args.batch_conditions, args.dev_conditions) < 1:
        p.error("Invalid rollout or training sizes")
    if not 0 <= args.ema_decay < 1 or not (args.beta >= 0 and args.lr > 0):
        p.error("Invalid optimizer or reference configuration")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.cache_root = (args.cache_root or args.output / "reward_cache").resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    from aligndit.rl.awm_model import (
        CHECKPOINT_SHA256, CONFIG_NAME, build_source, ensure_checkpoint_contract, source_checkpoint,
    )
    from aligndit.rl.rewards import RewardScorer

    pair_sha = PAIR_SHA256
    if args.cross_equal:
        from aligndit.rl.cross_equal import read_equal
        pairs, dev, pair_sha = read_equal(args.data_root, args.cache_root)
    else:
        pairs, dev = read_splits(args.data_root)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(pair_manifest_sha256=pair_sha, rl_train=len(pairs), rl_dev=len(dev), reward_order=REWARDS)
    if args.cross_equal:
        config.update(protocol="celebvdub_cross_equal", dev_targets=len(dev), ctc_policy="off")
    else:
        config.pop("cross_equal")
    config.update(base_update=150000, base_sha256=CHECKPOINT_SHA256,
                  base_checkpoint=str(source_checkpoint(args.data_root)), base_config=CONFIG_NAME)
    config = json.loads(json.dumps(config))
    path = args.output / "run_config.json"
    rl_dir = Path(__file__).resolve().parent
    source_files = ["train_awm.py", "awm_model.py", "experiment_data.py", "rewards.py", "reward_worker.py", "mouths.py"]
    if args.cross_equal:
        source_files += ["cross_equal.py", "../../../scripts/select_cross_equal.py"]
    source_files += [
        "../script/eval/infer_celebvdub_semantic_vae_s1.py", "../script/eval/infer_setting2_dubbing.py",
        "../script/eval/semantic_vae_decoder.py", "../model/cfm_vt.py", "../model/backbone/dit_vt_mm.py",
        "../model/fixed_temporal_band.py", "../model/fixed_temporal_band_contract.py", "../model/modules.py",
        "../script/misc/avhubert_utils.py", "../script/misc/extract_avhubert.py", "../script/misc/crop_mouth_celebvdub.py",
        f"../config/{CONFIG_NAME}",
        "../config/finetune_celebvdub_mm_c2_svae_speaker_avt_joint_fixed_band_window13_av_va_libritts_pretrained.yaml",
        "../config/finetune_celebvdub_mm_c2_svae_speaker_avt_joint_fixed_band_window13_av_va.yaml",
        "../config/finetune_celebvdub_mm_c2_svae_speaker_avt_joint_fixed_band_av_va.yaml",
        "../config/finetune_celebvdub_mm_c2_semantic_vae_direct_speaker_ctc003_warmup.yaml",
        "../config/finetune_celebvdub_mm_c2_semantic_vae_direct_ctc003_warmup.yaml",
        "../config/finetune_celebvdub_mm_c2_semantic_vae_direct.yaml",
    ]
    if args.speakervid:
        if not args.cross_equal:
            raise ValueError("SpeakerVid requires --cross-equal")
        from aligndit.rl.cross_equal import balanced_batches
        from aligndit.rl.mixed_speaker import prepare_mixed

        pairs = prepare_mixed(args, balanced_batches(pairs, args.seed), config)
        source_files += ["mixed_speaker.py", "speakervid_condition.py"]
    source_hashes = {name: hashlib.sha256((rl_dir / name).read_bytes()).hexdigest() for name in source_files}
    source_path = args.output / "source_hashes.json"
    if source_path.exists() and json.loads(source_path.read_text()) != source_hashes:
        raise ValueError("Source changed since this run. Select a new output directory.")
    if path.exists():
        prior = json.loads(path.read_text())
        prior.setdefault("normalization", "batch")
        prior.setdefault("objective", "signed")
        prior.setdefault("formal", False)
        prior.setdefault("same_conditions", 0)
        prior.setdefault("recovery_every", 25)
        if args.formal and args.steps >= prior["steps"]:
            prior["steps"] = args.steps
        if prior != config:
            raise ValueError("Use a fresh output directory for a different experiment configuration")
    atomic_json(path, config)
    atomic_json(source_path, source_hashes)
    print(json.dumps(config), flush=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    source = build_source(args.data_root, torch.device(args.policy_device))
    ensure_checkpoint_contract(args.data_root, args.output / "checkpoints")
    scorer = RewardScorer(args.data_root, args.cache_root, torch.device(args.reward_device))
    try:
        if args.pilot_conditions:
            with SummaryWriter(str(args.output / "pilot_events"), purge_step=1) as writer:
                summary = pilot(args, source, scorer, pairs, writer)
            if summary["group_diagnostics"]["active_groups"] == 0:
                raise RuntimeError("All pilot groups have zero reward variance")
        if args.steps:
            if args.formal:
                dev_sample = dev if args.cross_equal else formal_dev_pairs(dev, args.dev_conditions, args.seed)
                manifest = args.output / "dev_targets.json"
                if manifest.exists() and json.loads(manifest.read_text()) != dev_sample:
                    raise ValueError("Formal dev manifest differs from saved target/reference conditions")
                atomic_json(manifest, dev_sample)
            else:
                dev_sample = stratified_sample(dev, args.dev_conditions, seed_for(args.seed, "eval-selection"))
            train(args, source, scorer, pairs, dev_sample)
    finally:
        scorer.close()


if __name__ == "__main__":
    main()

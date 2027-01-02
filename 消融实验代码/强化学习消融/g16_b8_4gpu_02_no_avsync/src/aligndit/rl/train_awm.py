"""Online group-relative AWM from the VoxDub 150k EMA, one update per rollout batch."""

import argparse
import copy
import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl import ctc_ties, reward_ablation
from aligndit.rl.cross_speaker import read_cross_splits
from aligndit.rl.experiment_data import (
    REWARDS,
    formal_dev_pairs,
    formal_training_batches,
    relative_advantages,
    seed_for,
)


BASE_UPDATE = 150_000
SAVE_EVERY = 250


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def score_candidate(scorer, condition, wave, index, seed):
    silent = wave.abs().max().item() < 1e-6
    if silent:
        from aligndit.rl.reward_worker import normalized_word_count

        reward = {"text": 0.0, "sync": -1.0, "spk": -1.0, "emo": -1.0}
        words = normalized_word_count(condition.target_text)
        counts = {"edits": words, "words": words}
    else:
        reward = scorer.score(condition, wave)
        counts = scorer.last_wer_counts
    reward = {name: float(reward[name]) for name in REWARDS}
    if not all(math.isfinite(value) for value in reward.values()):
        raise FloatingPointError(f"Invalid score at {condition.target_key}/{index}: {reward}")
    return {"candidate": index, "seed": seed, "silent": silent, "reward": reward, "wer": counts}


def generate(source, scorer, pair, count, seeds, nfe, pool, ctc=None):
    """Overlap one serial reward worker with the policy GPU. Preserve candidate order."""
    condition = source.condition(pair)
    jobs, endpoints, waves = [], [], []
    for i in range(count):
        seed = seed_for(*seeds, pair["target_key"], i)
        endpoint, wave = source.rollout(condition, seed, nfe=nfe)
        endpoint = endpoint.detach().cpu()
        if not torch.isfinite(endpoint).all() or not torch.isfinite(wave).all() or not wave.numel():
            raise FloatingPointError(f"Invalid rollout at {pair['target_key']}/{i}")
        if any(torch.equal(previous, endpoint) for previous in endpoints):
            raise RuntimeError(f"Identical endpoints for distinct initial noise at {pair['target_key']}/{i}")
        endpoints.append(endpoint)
        if ctc is not None:
            waves.append(wave)
        jobs.append(pool.submit(score_candidate, scorer, condition, wave, i, seed))
    group = {
        "target_key": pair["target_key"],
        "reference_key": pair["reference_key"],
        "protocol": pair["protocol"],
        "candidates": [job.result() for job in jobs],
    }
    if "ref_regime" in pair:
        group["ref_regime"] = pair["ref_regime"]
    if ctc is not None:
        ctc_ties.score_ties(group, waves, condition.target_text, ctc)
    return condition, endpoints, group


def trim_reward_cache(device):
    """Varying CTC sequence lengths leave cached CUDA blocks unavailable to the separate ASR process."""
    if device.type == "cuda" and torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) > 1024**3:
        torch.cuda.empty_cache()


def matrix(groups):
    return [[[c["reward"][r] for r in REWARDS] for c in group["candidates"]] for group in groups]


def dev_metrics(records):
    values = torch.tensor(matrix(records), dtype=torch.float64).mean((0, 1))
    stats = {key: values[j].item() for j, key in enumerate(REWARDS)}
    counts = [group["candidates"][0]["wer"] for group in records]
    stats["corpus_wer_pct"] = 100 * sum(row["edits"] for row in counts) / sum(row["words"] for row in counts)
    return stats


def evaluate_dev(args, source, scorer, dev, step, writer, ema, pool):
    path = args.output / "dev" / f"step_{step:06d}.json"
    records = []
    online = source.model
    source.model = ema
    try:
        for pair in dev:
            _, _, group = generate(source, scorer, pair, 1, (args.seed, "dev"), args.nfe, pool)
            records.append(group)
            if len(records) % 64 == 0:
                print(f"dev EMA step={step} conditions={len(records)}/{len(dev)}", flush=True)
    finally:
        source.model = online
    label = "ref_regime" if getattr(args, "dual_v4", False) else "protocol"
    metrics = {
        key: dev_metrics([g for g in records if g[label] == key])
        for key in sorted({g[label] for g in records})
    }
    atomic_json(
        path,
        {"rl_step": step, "policy": "ema", "records": records, "sampling_seed": args.seed, "protocol_metrics": metrics},
    )
    for protocol, stats in metrics.items():
        for name, value in stats.items():
            writer.add_scalar(f"dev/{protocol}/{name}", value, step)
    writer.flush()
    print(f"dev EMA step={step}", metrics, flush=True)


@torch.no_grad()
def update_ema(ema, model, decay):
    for avg, current in zip(ema.parameters(), model.parameters(), strict=True):
        if current.requires_grad:
            avg.lerp_(current.to(avg.device), 1.0 - decay)
    for avg, current in zip(ema.buffers(), model.buffers(), strict=True):
        avg.copy_(current)


def publish_final(last, final, *, final_only=False):
    """Publish the immutable final snapshot without serializing the optimizer twice."""
    if final_only:
        # One atomic rename leaves no additional checkpoint name at completion.
        os.replace(last, final)
        return
    tmp = final.with_suffix(".pt.tmp")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(last, tmp)
        except OSError:
            shutil.copyfile(last, tmp)
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)


def save_checkpoint(output, model, ema, optimizer, step, total_steps, *, recovery=False, final_only=False):
    if step % SAVE_EVERY and step != total_steps and not recovery:
        return
    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)
    last = folder / "model_last.pt"
    final = folder / f"model_{BASE_UPDATE + total_steps}.pt"
    path = last if step % SAVE_EVERY == 0 or recovery else final
    ema_state = {"ema_model." + key: value for key, value in ema.state_dict().items()}
    ema_state.update(initted=torch.tensor(True), step=torch.tensor(step))
    # Keep the five-key format consumed by the project's strict EMA inference loader.
    state = {
        "ema_model_state_dict": ema_state,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": {},
        "update": BASE_UPDATE + step,
    }
    tmp = path.with_suffix(".pt.tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"checkpoint step={step} {path}", flush=True)
    if step == total_steps and path == last:
        publish_final(last, final, final_only=final_only)
        print(f"final checkpoint {final}", flush=True)


def restore(output, model, ema, optimizer, total_steps, *, mixed=False, final_only=False):
    folder = output / "checkpoints"
    last = folder / "model_last.pt"
    final = folder / f"model_{BASE_UPDATE + total_steps}.pt"
    path = final if final.exists() else last
    if not path.exists():
        return 0
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    step = ckpt["update"] - BASE_UPDATE
    ema_state = ckpt["ema_model_state_dict"]
    if not 0 < step <= total_steps or step != int(ema_state["step"]) or not bool(ema_state["initted"]):
        raise RuntimeError(f"Inconsistent RL step or EMA in {path}")
    recovery = mixed and (step == 1 or step % 25 == 0)
    if (path == last and step % SAVE_EVERY and not recovery) or (path == final and step != total_steps):
        raise RuntimeError(f"Unexpected checkpoint step {step} in {path}")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    ema.load_state_dict(
        {k.removeprefix("ema_model."): v for k, v in ema_state.items() if k.startswith("ema_model.")}, strict=True
    )
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if step == total_steps and path == last:
        publish_final(last, final, final_only=final_only)  # Interrupted after replacing last, before publishing the final name.
    print(f"Restored step={step} from {path}", flush=True)
    return step


def train(args, source, scorer, pairs, dev, ctc=None):
    # Clone before restoring so regularization always compares to the original 150k EMA.
    reference = copy.deepcopy(source.model).eval().requires_grad_(False)
    ema = copy.deepcopy(reference).cpu()
    params = [param for param in source.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    mixed = getattr(args, "speakervid", False)
    start = restore(args.output, source.model, ema, optimizer, args.steps, mixed=mixed)

    def evaluate_saved(step):
        if getattr(args, "keep_eval_weights", False) and step < args.steps:
            # model_last is atomically replaced at the next save. Retain the evaluated EMA by hard link.
            folder = args.output / "checkpoints"
            snapshot = folder / f"model_{BASE_UPDATE + step}.pt"
            if not snapshot.exists():
                publish_final(folder / "model_last.pt", snapshot)
        if not (args.output / "dev/step_000000.json").exists():
            evaluate_dev(args, source, scorer, dev, 0, writer, reference, pool)
        if not (args.output / "dev" / f"step_{step:06d}.json").exists():
            try:
                evaluate_dev(args, source, scorer, dev, step, writer, ema.to(source.device), pool)
            finally:
                ema.cpu()

    if mixed:
        all_batches = (pairs[i:i + 8] for i in range(0, len(pairs), 8))
    elif getattr(args, "dual_v4", False):
        from aligndit.rl.dual_v4 import batches as dual_batches

        all_batches = dual_batches(pairs, args.batch_conditions, args.seed)
    else:
        all_batches = formal_training_batches(pairs, args.batch_conditions, args.same_conditions, args.seed)
    batches = itertools.islice(all_batches, start, args.steps)
    events = args.output / "events"
    purge = start + 1 if events.exists() else None
    with SummaryWriter(str(events), purge_step=purge) as writer, ThreadPoolExecutor(max_workers=1) as pool:
        if args.eval_every and start and (start % args.eval_every == 0 or start == args.steps):
            evaluate_saved(start)
        for step, batch in enumerate(batches, start + 1):
            began = time.monotonic()
            groups, inputs = [], []
            for pair in batch:
                condition, endpoints, group = generate(
                    source, scorer, pair, args.group, (args.seed, "train", step), args.nfe, pool, ctc
                )
                if ctc is not None and ctc.device != source.device:
                    trim_reward_cache(ctc.device)
                group["selection"] = pair.get("selection", "unfiltered")
                groups.append(group)
                inputs.append((condition, endpoints))
                if step == start + 1:
                    print(f"step={step} scored {len(groups)}/{len(batch)} conditions", flush=True)
            rollout_seconds = time.monotonic() - began
            advantages, _, stats = relative_advantages(
                matrix(groups), args.weights, normalization=getattr(args, "normalization", "batch")
            )
            if ctc is not None:
                advantages, tie_stats = ctc_ties.apply_ties(advantages, groups, args.ctc_weight, args.ctc_scale)
                stats.update(tie_stats)
            edits = [[c["wer"]["edits"] for c in g["candidates"]] for g in groups]
            stats.update(
                wer_mixed_groups=sum(min(e) == 0 < max(e) for e in edits),
                wer_perfect_groups=sum(max(e) == 0 for e in edits),
                wer_untied_groups=sum(min(e) < max(e) for e in edits),
                repeat_selected=sum(g["selection"] in ("repeat", "repeat_bigram") for g in groups),
                unstable_selected=sum(g["selection"] == "unstable" for g in groups),
            )
            total = args.group * len(batch)
            optimizer.zero_grad(set_to_none=True)
            means = {"policy": 0.0, "fm": 0.0, "reference_velocity": 0.0}
            for b, (condition, endpoints) in enumerate(inputs):
                for g, endpoint in enumerate(endpoints):
                    fm, drift = source.loss(
                        endpoint,
                        condition,
                        reference,
                        seed_for(args.seed, "renoise", step, groups[b]["target_key"], g),
                        args.mc,
                    )
                    policy = advantages[b, g].item() * fm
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
            stats.update(
                {"gradient_norm": norm, "rollout_seconds": rollout_seconds, "step_seconds": time.monotonic() - began}
            )
            for name, value in means.items():
                writer.add_scalar(f"loss/{name}", value, step)
            for name, value in stats.items():
                writer.add_scalar(f"rollout/{name}", value, step)
            for b, group in enumerate(groups):
                for g, candidate in enumerate(group["candidates"]):
                    candidate["advantage"] = advantages[b, g].item()
            atomic_json(
                args.output / "train" / f"step_{step:06d}.json",
                {"step": step, "loss": means, "stats": stats, "groups": groups},
            )
            writer.flush()
            print(
                f"step={step}/{args.steps} active={stats['active_groups']}/{len(batch)} grad={norm:.6g} "
                f"loss={means} seconds={stats['step_seconds']:.1f}",
                flush=True,
            )
            save_checkpoint(args.output, source.model, ema, optimizer, step, args.steps,
                            recovery=mixed and (step == 1 or step % 25 == 0))
            if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
                evaluate_saved(step)
    print(f"Completed VoxDub AWM at update {BASE_UPDATE + args.steps}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--output", type=Path)
    p.add_argument("--dual-v4", action="store_true", help="Balance short and standard cross-speaker prompts")
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--policy-device", default="cuda:0")
    p.add_argument("--reward-device", default="cuda:1")
    p.add_argument("--seed", type=int, default=666)
    p.add_argument(
        "--same-conditions", type=int, choices=[0], default=0, help="Only cross-speaker prompts are supported"
    )
    p.add_argument("--batch-conditions", type=int, default=8)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--mc", type=int, default=2)
    p.add_argument("--nfe", type=int, default=32)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--keep-eval-weights", action="store_true", help="Retain each evaluated RL snapshot")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--dev-conditions", type=int, default=104)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.95)
    p.add_argument("--weights", type=float, nargs=4, metavar=REWARDS)
    p.add_argument("--normalization", choices=("batch", "raw"), help="Per-reward scaling before group advantages")
    p.add_argument(
        "--ctc-weight",
        type=float,
        default=ctc_ties.DEFAULT_WEIGHT,
        help="Max absolute tie adjustment, 0 for the WER-only text control",
    )
    p.add_argument("--ctc-scale", type=float, default=ctc_ties.DEFAULT_SCALE)
    p.add_argument(
        "--ctc-dir",
        type=Path,
        default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/cache/ctc_alignment/facebook_wav2vec2_base_960h"),
    )
    p.add_argument("--speakervid", action="store_true", help="Mix half SpeakerVid in each prompt regime")
    args = p.parse_args()
    if args.weights is None:
        args.weights = list(reward_ablation.WEIGHTS) if args.speakervid else [1.0] * 4
    if args.normalization is None:
        args.normalization = reward_ablation.NORMALIZATION if args.speakervid else "batch"
    if args.speakervid and (
        tuple(args.weights) != reward_ablation.WEIGHTS or args.normalization != reward_ablation.NORMALIZATION
    ):
        p.error(f"Reward settings do not match this snapshot ({reward_ablation.NAME})")
    if args.cache_root is None:
        args.cache_root = Path("runs/grpo_awm") / ("cache_dual_v4" if args.dual_v4 else "cache")
    if args.dual_v4 and args.batch_conditions % 2:
        p.error("--dual-v4 needs an even number of conditions per step")
    if args.output is None:
        name = "cross_dual_v4_equal" if args.dual_v4 else "cross_speaker_short_equal"
        if args.speakervid:
            name = reward_ablation.ARM
        args.output = Path("runs/grpo_awm") / ("voxdub_150k_" + name)
    if args.keep_eval_weights and (not args.eval_every or args.eval_every % SAVE_EVERY):
        p.error("--keep-eval-weights requires validation on checkpoint boundaries")
    if not 0 <= args.ctc_weight <= 1 or not math.isfinite(args.ctc_scale) or args.ctc_scale <= 0:
        p.error("Invalid CTC tie adjustment")
    if args.ctc_weight and not args.weights[0]:
        p.error("Set --ctc-weight 0 when disabling text reward")
    args.ctc_dir = args.ctc_dir.resolve()
    if (
        args.group < 2
        or args.eval_every < 0
        or min(args.mc, args.nfe, args.steps, args.batch_conditions, args.dev_conditions) < 1
    ):
        p.error("Invalid rollout or training sizes")
    if not 0 <= args.ema_decay < 1 or not (args.beta >= 0 and args.lr > 0):
        p.error("Invalid optimizer or reference configuration")
    if not all(math.isfinite(x) and x >= 0 for x in args.weights) or not any(args.weights):
        p.error("Expected finite nonnegative reward weights with positive sum")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.cache_root = args.cache_root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.speakervid:
        from .parallel_g16 import init, start_workers
        from contextlib import ExitStack
        rank = init()
        try:
            with (args.output / f".rank{rank}.lock").open("a") as lock, ExitStack() as stack:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                workers = start_workers(args, rank, stack)
                run(args, rank, workers)
        finally:
            torch.distributed.destroy_process_group()
        return
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args, rank=0, workers=None):
    from aligndit.rl.awm_model import (
        CHECKPOINT_SHA256,
        CONFIG_NAME,
        CONFIG_PATH,
        build_source,
        ensure_checkpoint_contract,
        source_checkpoint,
    )
    from aligndit.rl.rewards import RewardScorer
    from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import load_composed_config

    cfg = load_composed_config(CONFIG_PATH)
    if args.dual_v4:
        from aligndit.rl.dual_v4 import read_dual

        pairs, dev, records, pair_sha256 = read_dual(cfg, args.cache_root)
        dev_sample = dev
        args.dev_conditions = len(dev)
    else:
        pairs, dev, records, pair_sha256 = read_cross_splits(cfg, args.cache_root)
        dev_sample = formal_dev_pairs(dev, min(len(dev), args.dev_conditions), args.seed, protocols=("s2",))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        pair_manifest_sha256=pair_sha256,
        rl_train=len(pairs),
        rl_dev=len(dev),
        reward_order=list(REWARDS),
        dev_targets=len(dev_sample),
        protocol="cross_dual_v4" if args.dual_v4 else "cross_speaker_short",
        ctc_files=ctc_ties.FILES if args.ctc_weight else {},
        ctc_min_spread=ctc_ties.MIN_SPREAD,
        ctc_policy="bounded_after_normalization_on_full_wer_ties" if args.ctc_weight else "off",
        normalization=args.normalization,
        objective="signed",
        save_every=SAVE_EVERY,
        base_update=BASE_UPDATE,
        base_sha256=CHECKPOINT_SHA256,
        base_checkpoint=str(source_checkpoint()),
        base_config=CONFIG_NAME,
    )
    rl_dir = Path(__file__).resolve().parent
    source_files = [
        "train_awm.py",
        "reward_ablation.py",
        "awm_model.py",
        "experiment_data.py",
        "ctc_ties.py",
        "cross_speaker.py",
        "rewards.py",
        "reward_worker.py",
        "../script/eval/infer_celebvdub_semantic_vae_s1.py",
        "../script/eval/infer_setting2_dubbing.py",
        "../script/eval/semantic_vae_decoder.py",
        "../model/cfm_vt.py",
        "../model/backbone/dit_vt_mm.py",
        "../model/fixed_temporal_band.py",
        "../model/fixed_temporal_band_contract.py",
        "../model/modules.py",
        "../model/speaker_embedding.py",
        "../script/misc/avhubert_utils.py",
        "../script/misc/extract_avhubert.py",
        f"../config/{CONFIG_NAME}",
    ]
    if args.dual_v4:
        source_files += ["dual_v4.py", "../../../scripts/select_dual_v4.py"]
    if args.speakervid:
        if not args.dual_v4:
            raise ValueError("SpeakerVid requires --dual-v4")
        from aligndit.rl.dual_v4 import batches
        from aligndit.rl.mixed_speaker import prepare_mixed

        if rank == 1:
            torch.distributed.barrier()  # Wait for the rank-zero manifest and config to be atomically published.
        pairs = prepare_mixed(args, batches(pairs, 8, args.seed), config)
        config.update(policy_devices=["cuda:0", "cuda:1"], reward_devices=["cuda:2", "cuda:3"],
                      reward_workers_per_device=2, reduction="global_mean_gloo_sum", global_candidates=args.group * args.batch_conditions,
                      policy_ranks=2, conditions_per_rank=4, batched_rollouts=True)
        source_files += ["parallel_g16.py", "group_rollout.py", "../../../scripts/run_dual_v4.sh"]
        source_files += ["mixed_speaker.py", "speakervid_condition.py", "../../../scripts/dual_v4_env.sh"]
    hashes = {name: hashlib.sha256((rl_dir / name).read_bytes()).hexdigest() for name in source_files}
    for name, value in (("run_config.json", config), ("source_hashes.json", hashes), ("dev_targets.json", dev_sample)):
        path = args.output / name
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f"{name} changed since this run. Select a new output directory.")
        else:
            atomic_json(path, value)
    if rank==0:
        print(json.dumps(config), flush=True)
    if args.speakervid:
        ensure_checkpoint_contract(args.output / "checkpoints")
        if rank==0:
            torch.distributed.barrier()
        args.policy_device=f"cuda:{rank}"
        args.reward_device=f"cuda:{rank+2}"
        print(f"rank={rank} loading VoxDub EMA 150000, {len(pairs)} scheduled pairs",flush=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    source = build_source(args.data_root, torch.device(args.policy_device), records)
    ensure_checkpoint_contract(args.output / "checkpoints")
    if args.speakervid:
        from .parallel_g16 import train_parallel
        return train_parallel(args, source, workers, pairs, dev_sample, rank)
    scorer = RewardScorer(args.data_root, args.cache_root, torch.device(args.reward_device))
    try:
        ctc = ctc_ties.FrozenCTC(args.ctc_dir, args.reward_device) if args.ctc_weight else None
        train(args, source, scorer, pairs, dev_sample, ctc)
    finally:
        scorer.close()


if __name__ == "__main__":
    main()

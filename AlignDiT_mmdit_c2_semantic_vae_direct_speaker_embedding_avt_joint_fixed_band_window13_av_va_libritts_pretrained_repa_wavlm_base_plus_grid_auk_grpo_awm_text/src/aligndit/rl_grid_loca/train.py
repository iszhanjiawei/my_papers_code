"""Train GRID AuK from its base EMA with within-utterance local flow rewards."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl.awm_model import BASE_UPDATE, CHECKPOINT_SHA256, build_source, default_checkpoint
from aligndit.rl.experiment_data import PAIR_SHA256, formal_dev_pairs, read_splits, seed_for
from aligndit.rl.train_awm import restore, update_ema
from aligndit.rl_grid_loca.objective import group_advantages, loss_terms
from aligndit.rl_grid_loca.scorer import LoCATimeLanePool, LoCATimeScorer
from aligndit.rl_grid_word_local.data import OnlineConditionSampler, load_word_spans
from aligndit.rl_grid_word_local.train import publish, read
from aligndit.rl_six.checkpoints import save_step
from aligndit.rl_six.train import metrics
from aligndit.rl_six_fourlane.parallel import collect_rollouts
from aligndit.rl_six_fourlane.train import evaluate


class LoCASampler(OnlineConditionSampler):
    def _update_hard(self, pools, step, groups):
        super()._update_hard(pools, step, groups)
        for group in groups:
            # A sentence tie with measured correct and erroneous frames can now
            # train the policy. Give it the priority of a one-edit contrast.
            if group["local"]["sentence_tied_local_active"]:
                pools[group["protocol"]][group["target_key"]] = (step, 1)


def write_contract(args, pool, heldout, spans):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(experiment="grid_auk_loca", base_update=BASE_UPDATE, base_sha256=CHECKPOINT_SHA256,
                  pair_sha256=PAIR_SHA256, rl_train_pool=len(pool), rl_dev=len(heldout),
                  sentence_reward="-word_edits", conditions_per_step=8, conditions_per_setting=4,
                  target_timebase_hz=40, s2_text_conditioning="target-only",
                  word_spans_sha256=hashlib.sha256(json.dumps(spans, sort_keys=True,
                                                    separators=(",", ":")).encode()).hexdigest())
    root = Path(__file__).resolve().parents[1]
    sources = [root / path for path in ("config/finetune_grid.yaml", "model/cfm_vt.py",
               "model/backbone/dit_vt_mm.py", "script/eval/grid_eval_inputs.py", "script/eval/grid_s1_common.py")]
    for package in ("rl_grid_loca", "rl_grid_word_local", "rl_six_fourlane", "rl_six", "rl_parallel", "rl"):
        sources.extend(sorted((root / package).glob("*.py")))
    sources.append(root / "rl_grid_loca/grid_homophones.tsv")
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for filename, expected in (("run_config.json", config), ("source_hashes.json", hashes)):
        path = args.output / filename
        if path.exists() and read(path) != expected:
            raise ValueError(f"LoCA run configuration or code changed: {path}")
        if not path.exists() and (args.output / "latest.json").exists():
            raise ValueError(f"Missing recovery contract: {path}")
        publish(path, expected)
    speaker = args.checkpoint.with_name("speaker_training_contract.json").read_bytes()
    path = args.output / "checkpoints" / "speaker_training_contract.json"
    if path.is_file() and path.read_bytes() != speaker:
        raise ValueError("Checkpoint speaker contract mismatch")
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(speaker)
    os.replace(tmp, path)
    print(json.dumps(config), flush=True)


def update_batch(args, source, scorer, reference, ema, optimizer, params, batch, parallel, step):
    began = time.monotonic()
    jobs = [(dict(pair, measure_word_times=True),
             [seed_for(args.seed, "train", step, pair["target_key"], j) for j in range(args.group)])
            for pair in batch]
    rows = list(collect_rollouts(source, scorer, jobs, args.nfe, True, parallel))
    num_frames = sum(cond.target_frames * len(endpoints) for cond, endpoints, _ in rows)
    optimizer.zero_grad(set_to_none=True)
    groups, losses, counts = [], Counter(), Counter()
    for pair, (cond, endpoints, group) in zip(batch, rows, strict=True):
        candidates = group["candidates"]
        if (pair["target_key"] != group["target_key"] or len(endpoints) != args.group
                or len(candidates) != args.group or any(c["reward"] != -c["edits"] for c in candidates)):
            raise ValueError("Unexpected rollout identities, group size or sentence rewards")
        sentence, delta, diagnostics = group_advantages(
            pair["target_text"], candidates, pair["word_spans"], cond.target_frames, local_weight=args.local_weight)
        group.update(sampling_source=pair["sampling_source"], word_spans=pair["word_spans"], local=diagnostics)
        groups.append(group)
        counts.update(diagnostics)
        counts["sentence_active_groups"] += int(sentence.any())
        counts["local_active_groups"] += int(delta.any())
        counts["hard_conditions"] += int(pair["sampling_source"] == "hard")
        weight = cond.target_frames / num_frames
        for j, (candidate, endpoint) in enumerate(zip(candidates, endpoints, strict=True)):
            # The local term is additive: a tied sentence can still update a word.
            advantage = sentence[j] + delta[j]
            candidate.update(advantage=sentence[j].item(), local_frames=int(delta[j].count_nonzero()),
                             local_negative_frames=int((delta[j] < 0).sum()),
                             local_positive_frames=int((delta[j] > 0).sum()))
            fm, policy, drift = loss_terms(source, endpoint, cond, reference,
                seed=seed_for(args.seed, "renoise", step, group["target_key"], j), k=args.mc,
                frame_advantage=advantage, positive_budget=args.positive_budget,
                negative_margin=args.negative_margin, relative_fraction=args.relative_fraction)
            loss = (policy + args.beta * drift) * weight
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite LoCA objective at step {step}")
            loss.backward()
            for name, val in (("policy", policy), ("fm", fm), ("reference_velocity", drift)):
                losses[name] += val.item() * weight
    norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True).item()
    if norm > 0:
        optimizer.step()
        update_ema(ema, source.model, args.ema_decay)
    losses["total"] = losses["policy"] + args.beta * losses["reference_velocity"]
    stats = metrics([c for g in groups for c in g["candidates"]])
    stats.update(counts, gradient_norm=norm, step_seconds=time.monotonic() - began)
    return groups, losses, stats


def train(args):
    pool, heldout = read_splits(args.data_root)
    spans = load_word_spans(args.data_root, pool)
    sampler = LoCASampler(pool, spans, args.seed)
    dev = [dict(p, focus_words_checked_on_real=[], measure_word_times=False)
           for p in formal_dev_pairs(heldout, args.dev_conditions, args.seed)]
    write_contract(args, pool, heldout, spans)
    publish(args.output / "dev_targets.json", dev)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.devices[0])
    torch.cuda.set_device(device)
    source = build_source(args.data_root, device, args.checkpoint)
    reference = copy.deepcopy(source.model).eval().requires_grad_(False)
    ema = copy.deepcopy(reference)
    params = [p for p in source.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    start = restore(args.output, source.model, ema, optimizer)
    print(f"Starting from base update {BASE_UPDATE}, restored LoCA step {start}.", flush=True)
    for step in range(1, start + 1):
        saved = read(args.output / "train" / f"step_{step:06d}.json")
        if saved["rl_step"] != step:
            raise ValueError(f"Wrong sampler recovery step {step}")
        sampler.replay(saved["groups"])
    scorer = LoCATimeScorer(args.data_root, args.output / "reward_cache", device)
    try:
        with LoCATimeLanePool(args, source.model) as parallel, SummaryWriter(
                str(args.output / "events"), purge_step=start + 1 if start else None) as writer:
            def evaluate_saved(step):
                evaluate(args, source, scorer, reference, dev, 0, writer, parallel)
                evaluate(args, source, scorer, ema, dev, step, writer, parallel)

            if start and (start % args.eval_every == 0 or start == args.steps):
                evaluate_saved(start)
            for step in range(start + 1, args.steps + 1):
                groups, losses, stats = update_batch(args, source, scorer, reference, ema, optimizer,
                                                     params, sampler.next_batch(), parallel, step)
                publish(args.output / "train" / f"step_{step:06d}.json",
                        dict(rl_step=step, groups=groups, loss=losses, stats=stats))
                sampler.observe(groups)
                for prefix, values in (("loss", losses), ("rollout", stats)):
                    for key, value in values.items():
                        writer.add_scalar(f"{prefix}/{key}", value, step)
                writer.flush()
                print(f"LoCA {step}/{args.steps} local={stats['local_active_groups']}/{len(groups)} "
                      f"tied_local={stats['sentence_tied_local_active']} grad={stats['gradient_norm']:.5g} "
                      f"sample_WER={stats['corpus_wer_pct']:.3f}% seconds={stats['step_seconds']:.1f}", flush=True)
                due_dev = step % args.eval_every == 0 or step == args.steps
                if step == 1 or due_dev or step % args.recovery_every == 0:
                    save_step(args.output, source.model, ema, optimizer, step, milestone=(step == 1 or due_dev),
                              recovery_slot=(step // args.recovery_every) % 2)
                if due_dev:
                    evaluate_saved(step)
    finally:
        scorer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    parser.add_argument("--devices", nargs=4, default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    for name, default in (("steps", 1000), ("mc", 2), ("group", 4), ("nfe", 32), ("dev-conditions", 256),
                          ("eval-every", 250), ("recovery-every", 25), ("seed", 666)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("local-weight", 0.2), ("positive-budget", 0.1), ("negative-margin", 0.1),
                          ("relative-fraction", 0.5), ("beta", 0.025), ("lr", 1e-6),
                          ("grad-clip", 0.5), ("ema-decay", 0.95)):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    devices = [torch.device(d) for d in args.devices]
    if len(set(devices)) != 4 or any(d.type != "cuda" or d.index is None for d in devices):
        parser.error("Four distinct CUDA devices are required")
    if (min(args.steps, args.mc, args.nfe, args.dev_conditions, args.eval_every, args.recovery_every) < 1
            or args.group < 2 or not all(math.isfinite(v) for v in vars(args).values() if isinstance(v, float))
            or min(args.local_weight, args.positive_budget, args.negative_margin, args.lr, args.grad_clip) <= 0
            or args.beta < 0 or not 0 < args.relative_fraction <= 1 or not 0 <= args.ema_decay < 1):
        parser.error("Invalid LoCA training parameters")
    args.data_root = args.data_root.resolve(strict=True)
    args.output = args.output.resolve()
    args.checkpoint = default_checkpoint(args.data_root).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()

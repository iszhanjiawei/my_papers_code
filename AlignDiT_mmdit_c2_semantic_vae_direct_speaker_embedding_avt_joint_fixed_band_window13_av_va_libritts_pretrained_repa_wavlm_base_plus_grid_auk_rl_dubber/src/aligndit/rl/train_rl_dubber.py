"""Online GRID AuK post-training, starting from the pinned 100k EMA policy."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import time

import torch
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from aligndit.rl.rewards import RewardScorer
from aligndit.rl.rl_adapters import adapter_state, install_adapters, load_adapter_state, set_policy, update_old
from aligndit.rl.rl_grid_data import get_group_input, load_grid_dataset
from aligndit.rl.rl_objective import gdpo_weights, nft_loss_terms, risk_mask
from aligndit.rl.rl_rollout import decode_waveforms, predict_velocity, prepare_conditions, sample_rollouts
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import build_model, load_composed_config, load_normalization
from aligndit.script.eval.semantic_vae_decoder import load_semantic_vae_decoder, read_json_object, sha256_file


PROJECT = Path(__file__).resolve().parents[3]
WORKSPACE = PROJECT.parents[1]
GRID_CONFIG = PROJECT / "src/aligndit/config/finetune_grid.yaml"
SFT_STEP = 100000
# Recorded by the original AuK run's completed GRID S1 and S2 evaluations.
SFT_SHA256 = "c39c66a7484c15974597df7ed038b499018bf4a9c74aa3f2848f8d0f3c6b3937"
REWARDS = ("text", "sync", "spk", "emo")


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=PROJECT / "src/aligndit/config/rl_dubber.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Exact GRID AuK model_100000.pt with its original sidecar")
    parser.add_argument("--output", type=Path, default=PROJECT / "runs/grid_auk_100k_rl_dubber")
    parser.add_argument("--reward-cache", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reward-device", default="cuda:3")
    parser.add_argument("--resume", action="store_true", help="Continue this run from last.pt")
    parser.add_argument("overrides", nargs="*", help="Recipe overrides, e.g. gradient_microbatch=2")
    args = parser.parse_args()
    conf = OmegaConf.load(args.recipe)
    OmegaConf.set_struct(conf, True)
    conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(args.overrides))
    positive = ("rank", "euler_steps", "conditions_per_update", "rollout_microbatch", "gradient_microbatch",
                "updates", "save_every")
    if any(type(conf[k]) is not int or conf[k] < 1 for k in positive) or type(conf.group_size) is not int or conf.group_size < 2:
        parser.error("Expect positive integer run sizes and group_size >= 2")
    if len(conf.reward_weights) != 4 or any(not math.isfinite(w) or w < 0 for w in conf.reward_weights) or not any(conf.reward_weights):
        parser.error("Provide four finite nonnegative reward weights with at least one active objective")
    if any(not math.isfinite(conf[k]) or conf[k] <= 0 for k in
           ("learning_rate", "reward_scale", "normalization_eps", "nft_beta", "max_grad_norm")):
        parser.error("Learning rate, normalization scales, NFT beta and max_grad_norm must be positive")
    if not (0 <= conf.old_decay < 1 and 0 <= conf.wer_threshold and -1 <= conf.avsync_threshold <= 1
            and 0 <= conf.kl_alpha and 0 <= conf.weight_decay):
        parser.error("Invalid risk threshold, KL coefficient, weight or old-policy decay")
    return args, conf


def generate_group(model, decoder, scorer, dataset, index, cfg, stats, generator):
    batch, pair, sample_count = get_group_input(dataset, index)
    fixed = prepare_conditions(model, batch)
    candidates, scores = [], []
    for start in range(0, cfg.group_size, cfg.rollout_microbatch):
        n = min(cfg.rollout_microbatch, cfg.group_size - start)
        chunk = fixed.repeat_interleave(n)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            endpoint = sample_rollouts(model, chunk, cfg.euler_steps, generator)
        waves = decode_waveforms(decoder, endpoint, chunk.mask, *stats, [sample_count] * n)
        candidates.append(endpoint.detach())
        scores.extend(scorer.score(pair, wave) for wave in waves)
    return fixed, torch.cat(candidates), scores, pair


def backward_group(model, fixed, clean, weights, risk, total_candidates, total_risky, cfg, generator):
    """Microbatch numerators, retaining the denominators of the complete rollout batch."""
    device = clean.device
    loss_sums = torch.zeros(2, device=device)
    for start in range(0, len(clean), cfg.gradient_microbatch):
        rows = slice(start, start + cfg.gradient_microbatch)
        endpoint = clean[rows].float()
        chunk = fixed.repeat_interleave(len(endpoint))
        noise = torch.randn(endpoint.shape, device=device, generator=generator).masked_fill_(~chunk.mask[..., None], 0)
        t = torch.rand(len(endpoint), device=device, generator=generator)
        state = torch.lerp(noise, endpoint, t[:, None, None])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                set_policy(model, "old")
                old = predict_velocity(model, chunk, state, t)
                set_policy(model, "reference")
                reference = predict_velocity(model, chunk, state, t)
            set_policy(model, "current")
            current = predict_velocity(model, chunk, state, t)
        nft, kl = nft_loss_terms(current, old, reference, endpoint - noise, weights[rows], chunk.mask, cfg.nft_beta)
        nft_part = nft.sum() / total_candidates
        kl_part = (kl * risk[rows]).sum() / total_risky
        (nft_part + cfg.kl_alpha * kl_part).backward()
        loss_sums += torch.stack((nft_part.detach(), kl_part.detach()))
    return loss_sums


def train_step(model, decoder, scorer, dataset, indices, stats, optimizer, params, cfg, generator):
    set_policy(model, "old")
    groups = [generate_group(model, decoder, scorer, dataset, i, cfg, stats, generator) for i in indices]
    device = next(model.parameters()).device
    rewards = torch.tensor([[[0.0 if k == "emo" and cfg.reward_weights[3] == 0 else r[k]
                              for k in REWARDS] for r in group[2]] for group in groups], device=device)
    wer = torch.tensor([[r["wer"] for r in group[2]] for group in groups], device=device)
    advantages, weights = gdpo_weights(rewards, list(cfg.reward_weights), cfg.reward_scale, cfg.normalization_eps)
    risk = risk_mask(wer, rewards[:, :, 1], cfg.wer_threshold, cfg.avsync_threshold)
    total_risky = max(1, risk.sum().item())
    optimizer.zero_grad(set_to_none=True)
    sums = torch.zeros(2, device=device)
    for j, (fixed, clean, _, _) in enumerate(groups):
        sums += backward_group(model, fixed, clean, weights[j], risk[j], weights.numel(), total_risky, cfg, generator)
    norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True)
    if not torch.isfinite(sums).all():
        raise FloatingPointError("Non-finite rollout loss")
    optimizer.step()
    update_old(model, cfg.old_decay)
    nft, kl = sums.tolist()
    metrics = {"loss/total": nft + cfg.kl_alpha * kl, "loss/nft": nft, "loss/conditional_kl": kl,
               "reward/raw_wer": wer.mean().item(), "risk/fraction": risk.float().mean().item(),
               "advantage/std": advantages.std().item(), "optimizer/gradient_norm": norm.item()}
    for j, name in enumerate(REWARDS):
        if j != 3 or cfg.reward_weights[3]:
            metrics["reward/" + name] = rewards[:, :, j].mean().item()
            metrics["group_std/" + name] = rewards[:, :, j].std(dim=1).mean().item()
    audit = [{"pair": group[3], "rewards": group[2], "advantages": advantages[i].tolist(),
              "weights": weights[i].tolist(), "risk": risk[i].tolist()} for i, group in enumerate(groups)]
    return metrics, audit


def save_checkpoint(path, model, optimizer, cfg, step, contract):
    state = {"step": step, "sft_step": SFT_STEP, "sft_sha256": SFT_SHA256, "adapter_rank": cfg.rank,
             "adapter_state": adapter_state(model), "optimizer": optimizer.state_dict(), "contract": contract}
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args, cfg):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    config = load_composed_config(GRID_CONFIG)
    parent_project = PROJECT.with_name(PROJECT.name.removesuffix("_rl_dubber"))
    checkpoint = args.checkpoint or (parent_project / config.ckpts.save_dir / "model_100000.pt")
    print(f"Verifying GRID AuK 100k EMA at {checkpoint}", flush=True)
    if sha256_file(checkpoint) != SFT_SHA256:
        raise ValueError("SFT file hash differs from the original GRID AuK 100k run")
    dataset = load_grid_dataset(config)
    if len(dataset) < cfg.conditions_per_update:
        raise ValueError("Too few training conditions for the requested batch")
    model = build_model(GRID_CONFIG, checkpoint, SFT_STEP, device)
    params = install_adapters(model, cfg.rank)
    model.eval()
    cache = Path(config.datasets.cache_root)
    decoder, _ = load_semantic_vae_decoder(repo=WORKSPACE / "papers_codes/Semantic-VAE",
        checkpoint_root=WORKSPACE / "Semantic-VAE/semantic_vae_1000k", device=device,
        cache_spec=read_json_object(cache / "state/latents/spec.json"))
    mean, std, _ = load_normalization(Path(config.datasets.normalization_path))
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    recipe = OmegaConf.to_container(cfg, resolve=True)
    contract = {"sft_sha256": SFT_SHA256, "sft_step": SFT_STEP, "pairs_sha256": sha256_file(config.datasets.pair_manifest),
                "recipe": {k: v for k, v in recipe.items() if k not in ("save_every", "updates")}}
    last = args.output / "last.pt"
    start = 0
    if args.resume:
        saved = torch.load(last, weights_only=True, map_location="cpu", mmap=True)
        if saved["contract"] != contract:
            raise ValueError("Resume recipe, base or pairing differs from the saved run")
        load_adapter_state(model, saved["adapter_state"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        del saved
    elif last.exists() or (args.output / "run.json").exists():
        raise FileExistsError(f"Run already exists in {args.output}, use --resume or a new output")
    metadata = dict(contract, sft_path=str(checkpoint), optimizer="AdamW", updates=cfg.updates,
                    train_conditions=len(dataset), trainable_parameters=sum(p.numel() for p in params),
                    device=str(device), reward_device=args.reward_device)
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    audits = args.output / "rollouts"
    audits.mkdir(exist_ok=True)
    print(f"Loaded {len(dataset)} GRID training pairs, {metadata['trainable_parameters']:,} LoRA parameters. "
          f"Starting at RL step {start}.", flush=True)
    scorer = RewardScorer(cache.parent, args.reward_cache or args.output / "reward_cache",
                          torch.device(args.reward_device), include_emotion=bool(cfg.reward_weights[3]))
    writer = SummaryWriter(str(args.output / "events"), purge_step=start + 1 if args.resume else None)
    try:
        permutation_epoch = None
        for step in range(start + 1, cfg.updates + 1):
            then = time.monotonic()
            offset = (step - 1) * cfg.conditions_per_update
            indices = []
            for slot in range(offset, offset + cfg.conditions_per_update):
                epoch, position = divmod(slot, len(dataset))
                if epoch != permutation_epoch:
                    permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(cfg.seed + epoch))
                    permutation_epoch = epoch
                indices.append(int(permutation[position]))
            generator = torch.Generator(device=device).manual_seed(cfg.seed + step)
            metrics, audit = train_step(model, decoder, scorer, dataset, indices, (mean, std), optimizer, params, cfg, generator)
            metrics["time/seconds"] = time.monotonic() - then
            for key, value in metrics.items():
                writer.add_scalar(key, value, step)
            writer.flush()
            record = {"step": step, "metrics": metrics, "groups": audit}
            (audits / f"{step:05d}.json").write_text(json.dumps(record, allow_nan=False) + "\n")
            if step == start + 1 or step % cfg.save_every == 0 or step == cfg.updates:
                save_checkpoint(last, model, optimizer, cfg, step, contract)
            print(json.dumps(dict(step=step, **metrics), allow_nan=False), flush=True)
    finally:
        writer.close()
        scorer.close()


if __name__ == "__main__":
    os.chdir(PROJECT)
    args, cfg = options()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, cfg)

"""Validate LibriTTS EMA migration and real fixed AV/VA band + REPA batches on one GPU.

This is a forward/backward integration test only: it does not update weights,
write checkpoints, or start a training job. Select the GPU with
CUDA_VISIBLE_DEVICES and retain stdout as the validation report.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import hydra
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from aligndit.model.cfm_vt import CFM_VT
from aligndit.model.fixed_temporal_band import FixedTemporalBand
from aligndit.model.modules import PrecomputedAudioRepresentation
from aligndit.model.semantic_vae_dataset import SemanticVaeCelebVDubDataset
from aligndit.model.libritts_pretrained_migration import load_libritts_ema_into_model
from f5_tts.model.utils import get_tokenizer


def check_libritts_transfer(model, config):
    """Check every transferred tensor, including padding and reordered vocabulary rows."""
    projection = "transformer.repa_projector.0.weight"
    visual = "transformer.transformer_blocks.0.v_attn.to_q.weight"
    state = model.state_dict()
    fresh_samples = {key: state[key].clone() for key in (projection, visual)}
    ckpts = config.ckpts
    report = load_libritts_ema_into_model(
        model, ckpts.pretrained_path, OmegaConf.to_container(config, resolve=True)
    )
    assert report["parent_update"] == ckpts.expected_parent_update
    assert report["source_key_count"] == 704 and report["target_key_count"] == 710
    assert "transformer.speaker_proj.weight" in report["loaded_keys"]
    assert isinstance(model.transformer.temporal_band, FixedTemporalBand)
    assert all(block.temporal_band_bidirectional for block in model.transformer.transformer_blocks[:12])
    assert all(f"transformer.transformer_blocks.{i}.cross_attn.v_proj_weight" in report["loaded_keys"]
               for i in range(12))
    for key, value in fresh_samples.items():
        assert key in report["new_target_keys"] and torch.equal(value, state[key]), key
    payload = torch.load(ckpts.pretrained_path, mmap=True, weights_only=True, map_location="cpu")
    ema = payload["ema_model_state_dict"]
    for key in report["loaded_keys"]:
        expected = ema["ema_model." + key]
        if key in report["row_remappings"]:
            expected = expected[report["row_remappings"][key]]
        assert torch.equal(state[key], expected), key
    print(f"[OK] LibriTTS EMA update={report['parent_update']}, loaded={report['loaded_key_count']}, "
          f"fresh={report['new_target_key_count']}, ignored={len(report['ignored_source_keys'])}, "
          f"remapped={list(report['row_remappings'])}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-name", default="finetune_celebvdub_mm_c2_svae_speaker_fixed_band_av_va_repa_wavlm_base_plus"
    )
    parser.add_argument("--max-frames", type=int, default=160)
    parser.add_argument("--parent-checkpoint", type=Path)
    parser.add_argument("--parent-update", type=int)
    parser.add_argument("--parent-vocab", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("The real-parent integration test requires a CUDA device")
    device = torch.device("cuda:0")
    config_dir = Path(__file__).resolve().parents[2] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name=args.config_name)
    torch.manual_seed(int(config.seed))
    ckpts = config.ckpts
    if args.parent_checkpoint is not None:
        ckpts.pretrained_path = str(args.parent_checkpoint.resolve(strict=True))
    if args.parent_update is not None:
        ckpts.expected_parent_update = args.parent_update
    if args.parent_vocab is not None:
        ckpts.libritts_vocab_path = str(args.parent_vocab.resolve(strict=True))

    dataset_config = OmegaConf.to_container(config.datasets, resolve=True)
    dataset_parameters = inspect.signature(SemanticVaeCelebVDubDataset).parameters
    dataset = SemanticVaeCelebVDubDataset(
        **{key: value for key, value in dataset_config.items() if key in dataset_parameters}
    )
    selected = [
        index for index, record in enumerate(dataset.records)
        if record["ctc_feasible_40hz"] and 64 <= record["latent_frames"] <= args.max_frames
    ][:2]
    if len(selected) != 2:
        raise RuntimeError("Need two real CTC-feasible examples between 64 and --max-frames frames")
    batch = dataset.collate_fn([dataset[index] for index in selected])
    print(json.dumps({
        "selected_utterances": batch["utterance_keys"],
        "latent_lengths": batch["mel_lengths"].tolist(),
        "text_lengths": batch["text_lengths"].tolist(),
        "speaker_norms": batch["speaker_embedding"].norm(dim=1).tolist(),
    }), flush=True)
    assert batch["mel"].shape[1] == 64
    assert batch["speaker_embedding"].shape == (2, 192)
    assert torch.equal(batch["mel_lengths"], batch["video_lengths"])

    vocab_char_map, vocab_size = get_tokenizer(config.datasets.vocab_path, "custom")
    model_cls = hydra.utils.get_class(f"aligndit.model.{config.model.backbone}")
    audio = config.model.audio_representation
    model = CFM_VT(
        transformer=model_cls(**config.model.arch, text_num_embeds=vocab_size, mel_dim=audio.channels),
        mel_spec_module=PrecomputedAudioRepresentation(audio.channels, audio.sample_rate, audio.hop_length),
        num_channels=audio.channels,
        vocab_char_map=vocab_char_map,
        audio_video_ratio=config.model.arch.audio_video_ratio,
        ctc_lambda=config.model.ctc_lambda,
        repa_lambda=config.model.repa_lambda,
    )
    check_libritts_transfer(model, config)
    speaker_before = model.transformer.speaker_proj.weight.detach().clone()
    gc.collect()

    model.to(device).train()
    forward_kwargs = {
        "inp": batch["mel"].permute(0, 2, 1).to(device),
        "text": batch["text"],
        "lens": batch["mel_lengths"].to(device),
        "text_lens": batch["text_lengths"].to(device),
        "video": batch["video"].to(device),
        "video_lens": batch["video_lengths"].to(device),
        "speaker_embedding": batch["speaker_embedding"].to(device),
        "repa_features": batch["repa_features"].to(device),
        "repa_feature_lens": batch["repa_feature_lengths"].to(device),
    }
    assert not forward_kwargs["repa_features"].requires_grad
    assert not forward_kwargs["speaker_embedding"].requires_grad
    results = []
    for weight in (0.0, 0.03):
        torch.manual_seed(int(config.seed) + 1)
        torch.cuda.manual_seed_all(int(config.seed) + 1)
        model.zero_grad(set_to_none=True)
        model.ctc_lambda = weight
        torch.cuda.reset_peak_memory_stats(device)
        # Preserve configured dropout probabilities but force this validation
        # batch to take the full-conditioning branch so identity has a gradient.
        with patch("aligndit.model.cfm_vt.random", return_value=0.99), torch.autocast("cuda", dtype=torch.bfloat16):
            loss, components, _, prediction = model(**forward_kwargs)
        assert torch.isfinite(loss)
        assert "repa_loss" in components and 0 <= components["repa_loss"] <= 2
        expected_loss = components["diff_loss"] + config.model.repa_lambda * components["repa_loss"]
        expected_loss += weight * components.get("ctc_loss", 0.0)
        assert math.isclose(float(loss), expected_loss, rel_tol=1e-5, abs_tol=1e-6)
        assert all(math.isfinite(float(value)) for value in components.values())
        assert prediction.shape == forward_kwargs["inp"].shape
        assert torch.isfinite(prediction).all()
        if weight:
            assert components["ctc_loss"] > 0
        else:
            assert "ctc_loss" not in components
        loss.backward()
        speaker_grad = model.transformer.speaker_proj.weight.grad
        assert speaker_grad is not None and torch.isfinite(speaker_grad).all()
        speaker_grad_norm = float(speaker_grad.float().norm())
        assert speaker_grad_norm > 0
        offset = model.transformer.last_temporal_band_offset_seconds
        sigma = model.transformer.last_temporal_band_sigma_seconds
        assert torch.equal(offset, torch.zeros_like(offset))
        assert torch.equal(sigma, torch.full_like(sigma, 0.100))
        repa_gradients = [p.grad for p in model.transformer.repa_projector.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in repa_gradients)
        repa_norm = float(torch.stack([g.float().norm() for g in repa_gradients]).norm())
        assert repa_norm > 0
        global_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.max_grad_norm))
        assert math.isfinite(global_norm) and global_norm > 0
        assert torch.equal(model.transformer.speaker_proj.weight, speaker_before.to(device)), "unexpected update"
        result = {
            "ctc_lambda": weight,
            "total_loss": float(loss),
            **components,
            "speaker_grad_norm_pre_clip": speaker_grad_norm,
            "fixed_sigma_seconds": sigma[0, 0].item(),
            "repa_projector_grad_norm_pre_clip": repa_norm,
            "global_grad_norm_pre_clip": global_norm,
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
        del loss, prediction
    del model, forward_kwargs, batch
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({
        "result": "PASS",
        "config_name": args.config_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "parent_path": str(ckpts.pretrained_path),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "updates_performed": 0,
        "checks": results,
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

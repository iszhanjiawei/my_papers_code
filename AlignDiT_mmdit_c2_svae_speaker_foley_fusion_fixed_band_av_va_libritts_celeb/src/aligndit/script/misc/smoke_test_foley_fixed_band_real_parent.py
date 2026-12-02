"""Validate 12AT6A LibriTTS EMA transfer and real Foley fixed AV/VA batches on one GPU.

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
from aligndit.model.modules import PrecomputedAudioRepresentation
from aligndit.model.semantic_vae_dataset import SemanticVaeCelebVDubDataset
from aligndit.model.libritts_pretrained_migration import load_libritts_ema_into_model
from f5_tts.model.utils import get_tokenizer


FOLEY_CONFIG = "finetune_celebvdub_mm_c2_svae_speaker_foley_fixed_band_av_va_libritts"


def main(default_config=FOLEY_CONFIG) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default=default_config)
    parser.add_argument("--max-frames", type=int, default=160)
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
    )
    # Keep independent copies of target-only tensors. They must retain their
    # initial values when transferring from text joint attention to Foley CA.
    parent = torch.load(ckpts.pretrained_path, mmap=True, map_location="cpu", weights_only=True)
    source = {key.removeprefix("ema_model."): tensor for key, tensor in parent["ema_model_state_dict"].items()
              if key.startswith("ema_model.")}
    state = model.state_dict()
    fresh = {key: state[key].clone() for key in state.keys() - source.keys()}
    migration = load_libritts_ema_into_model(model, ckpts.pretrained_path, OmegaConf.to_container(config, resolve=True))
    assert migration["parent_update"] == 50_000
    assert len(source) == 802 and len(state) == 812
    assert migration["loaded_key_count"] == 608
    assert len(fresh) == 204 and set(migration["new_target_keys"]) == fresh.keys()
    assert len(migration["ignored_source_keys"]) == 194 and set(migration["ignored_source_keys"]) == source.keys() - state.keys()
    remaps = migration["row_remappings"]
    assert len(remaps) == 5
    for key, value in model.state_dict().items():
        if key in fresh:
            expected = fresh[key]
        elif key in remaps:
            expected = source[key].index_select(0, torch.tensor(remaps[key], dtype=torch.long))
        else:
            expected = source[key]
        assert torch.equal(value, expected), f"Transferred tensor differs: {key}"
    assert model.transformer.temporal_band_bidirectional
    assert not list(model.transformer.temporal_band.parameters())
    assert not any("repa" in name for name in state)
    del parent, source, state, fresh, value, expected
    gc.collect()
    print("[OK] 608 shared tensors transferred, 194 source-only skipped, 204 target-only preserved.", flush=True)

    model.to(device).train()
    forward_kwargs = {
        "inp": batch["mel"].permute(0, 2, 1).to(device),
        "text": batch["text"],
        "lens": batch["mel_lengths"].to(device),
        "text_lens": batch["text_lengths"].to(device),
        "video": batch["video"].to(device),
        "video_lens": batch["video_lengths"].to(device),
        "speaker_embedding": batch["speaker_embedding"].to(device),
    }
    assert not any("repa" in key for key in batch)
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
        expected_components = {"diff_loss", "ctc_loss"} if weight else {"diff_loss"}
        assert set(components) == expected_components
        expected_loss = components["diff_loss"] + weight * components.get("ctc_loss", 0.0)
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
        gradient = model.transformer.transformer_blocks[0].cross_attn_ada.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all()
        diagnostic_grad_norm = float(gradient.float().norm())
        assert diagnostic_grad_norm > 0
        global_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.max_grad_norm))
        assert math.isfinite(global_norm) and global_norm > 0
        result = {
            "ctc_lambda": weight,
            "total_loss": float(loss),
            **components,
            "speaker_grad_norm_pre_clip": speaker_grad_norm,
            "audio_text_gate_grad_norm_pre_clip": diagnostic_grad_norm,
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

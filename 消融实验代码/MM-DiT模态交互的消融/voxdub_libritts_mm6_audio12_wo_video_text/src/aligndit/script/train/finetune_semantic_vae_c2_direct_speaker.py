"""Train the isolated VoxDub 80h fixed-13 REPA model."""

import json
import math
import os
from importlib.resources import files
from pathlib import Path

import hydra
from accelerate.utils import set_seed
from omegaconf import OmegaConf

from aligndit.model.cfm_vt import CFM_VT
from aligndit.model.depth_allocation import MM_LAYERS, REPA_LAYER, validate_depth_allocation
from aligndit.model.fixed_temporal_band_contract import (
    make_fixed_band_contract,
    validate_fixed_band_training_config,
)
from aligndit.model.modules import PrecomputedAudioRepresentation
from aligndit.model.repa import (
    WAVLM_BASE_PLUS_CHECKPOINT_SHA256,
    WAVLM_BASE_PLUS_LAYER,
    WAVLM_BASE_PLUS_MODEL_ID,
    WAVLM_BASE_PLUS_REVISION,
    validate_repa_cache_metadata,
)
from aligndit.model.semantic_vae_voxdub_dataset import (
    VOXDUB_DATASET_NAME,
    SemanticVaeVoxDubDataset,
    validate_voxdub_ready,
)
from aligndit.model.speaker_embedding import validate_speaker_cache_metadata
from aligndit.model.trainer_semantic_vae_direct_speaker import SemanticVaeDirectC2SpeakerTrainer
from aligndit.model.trainer_semantic_vae_fixed_band import SemanticVaeFixedBandTrainer
from f5_tts.model.utils import get_tokenizer


os.chdir(str(files("aligndit").joinpath("../..")))


def validate_repa_training_config(model_cfg):
    """Validate the fixed reference REPA recipe and pinned VoxDub targets."""

    repa_lambda = float(OmegaConf.select(model_cfg, "model.repa_lambda", default=0.0))
    if not math.isfinite(repa_lambda) or repa_lambda < 0:
        raise ValueError(f"repa_lambda must be finite and non-negative, got {repa_lambda}")
    if repa_lambda == 0:
        return None
    expected = {
        "model.repa_lambda": 0.1,
        "model.arch.repa_layer": REPA_LAYER,
        "model.arch.repa_target_dim": 768,
        "model.arch.repa_projector_dim": 2048,
        "datasets.repa_feature_dim": 768,
        "datasets.repa_model_id": WAVLM_BASE_PLUS_MODEL_ID,
        "datasets.repa_model_revision": WAVLM_BASE_PLUS_REVISION,
        "datasets.repa_checkpoint_sha256": WAVLM_BASE_PLUS_CHECKPOINT_SHA256,
        "datasets.repa_teacher_layer": WAVLM_BASE_PLUS_LAYER,
    }
    for key, expected_value in expected.items():
        actual = OmegaConf.select(model_cfg, key)
        if actual != expected_value:
            raise ValueError(f"REPA contract mismatch: {key}={actual!r}, expected {expected_value!r}")
    if any(
        "repa_wavlm_base_plus" not in str(value)
        for value in (model_cfg.model.name, model_cfg.ckpts.save_dir)
    ):
        raise ValueError("REPA runs require dedicated model.name and ckpts.save_dir")
    return validate_repa_cache_metadata(
        model_cfg.datasets.repa_feature_cache_dir,
        expected_manifest_sha256=model_cfg.datasets.expected_manifest_sha256,
        expected_count=int(model_cfg.datasets.expected_record_count),
        expected_dim=int(model_cfg.datasets.repa_feature_dim),
        model_id=model_cfg.datasets.repa_model_id,
        model_revision=model_cfg.datasets.repa_model_revision,
        checkpoint_sha256=model_cfg.datasets.repa_checkpoint_sha256,
        teacher_layer=int(model_cfg.datasets.repa_teacher_layer),
    )


def validate_voxdub_config_ready(model_cfg):
    data = model_cfg.datasets
    ckpts = model_cfg.ckpts
    validate_depth_allocation(model_cfg.model.arch)
    if not model_cfg.model.arch.temporal_band_enabled or ckpts.initialization_mode != "libritts_text_audio":
        raise ValueError("Depth ablations require the fixed AVT band and LibriTTS EMA initialization")
    if model_cfg.model.ctc_lambda != 0.03:
        raise ValueError("Depth ablations retain the 0.03 CTC target weight")
    if (model_cfg.optim.run_until_update != 150_000 or ckpts.save_per_updates != 150_000
            or ckpts.last_per_updates != 0 or ckpts.keep_last_n_checkpoints == 0):
        raise ValueError("This ablation saves only model_150000.pt, without rolling checkpoints")
    if model_cfg.model.arch.get("video_text_interaction") is not False:
        raise ValueError("The VoxDub ablation must disable both V-to-T and T-to-V attention")
    if any("wo_video_text" not in name for name in (model_cfg.model.name, Path(ckpts.save_dir).name)):
        raise ValueError("Use a dedicated wo_video_text experiment name and checkpoint directory")
    if data.name != VOXDUB_DATASET_NAME:
        raise ValueError("This experiment only trains VoxDub80h")
    if "voxdub" not in Path(model_cfg.ckpts.save_dir).resolve().name.lower():
        raise ValueError("VoxDub requires its own checkpoint directory")
    if "voxdub" not in model_cfg.model.name.lower() or model_cfg.model.repa_lambda != 0.1:
        raise ValueError("Expected a VoxDub run with the WavLM REPA objective")
    root = Path(data.cache_root).resolve(strict=True)
    for field, relative in (("speaker_embedding_cache_dir", "camp"), ("repa_feature_cache_dir", "wavlm")):
        if Path(data[field]).resolve(strict=True) != root / relative:
            raise ValueError(f"{field} must belong to the selected VoxDub cache")
    return validate_voxdub_ready(
        root,
        inventory_sha256=data.expected_inventory_sha256,
        train_sha256=data.expected_manifest_sha256,
    )


def dataset_from_config(model_cfg):
    """Only the verified train partition may enter the optimizer."""
    validate_voxdub_config_ready(model_cfg)
    return SemanticVaeVoxDubDataset(
        expected_split_counts=dict(model_cfg.datasets.voxdub_split_counts),
        expected_ctc_infeasible_count=int(model_cfg.datasets.voxdub_ctc_infeasible_count),
        manifest_path=model_cfg.datasets.manifest_path,
        cache_root=model_cfg.datasets.cache_root,
        normalization_path=model_cfg.datasets.normalization_path,
        vocab_path=model_cfg.datasets.vocab_path,
        expected_manifest_sha256=model_cfg.datasets.expected_manifest_sha256,
        expected_inventory_sha256=model_cfg.datasets.expected_inventory_sha256,
        expected_normalization_sha256=model_cfg.datasets.expected_normalization_sha256,
        expected_vocab_sha256=model_cfg.datasets.expected_vocab_sha256,
        expected_record_count=model_cfg.datasets.expected_record_count,
        speaker_embedding_cache_dir=model_cfg.datasets.speaker_embedding_cache_dir,
        speaker_embedding_dim=int(model_cfg.datasets.speaker_embedding_dim),
        speaker_embedding_model_id=model_cfg.datasets.speaker_embedding_model_id,
        speaker_embedding_checkpoint_sha256=model_cfg.datasets.speaker_embedding_checkpoint_sha256,
        repa_feature_cache_dir=model_cfg.datasets.repa_feature_cache_dir,
        repa_feature_dim=int(model_cfg.datasets.repa_feature_dim),
        repa_model_id=model_cfg.datasets.repa_model_id,
        repa_model_revision=model_cfg.datasets.repa_model_revision,
        repa_checkpoint_sha256=model_cfg.datasets.repa_checkpoint_sha256,
        repa_teacher_layer=int(model_cfg.datasets.repa_teacher_layer),
    )


def make_repa_contract(model_cfg, dataset):
    """Describe the train-only auxiliary supervision and validated target cache."""

    if float(OmegaConf.select(model_cfg, "model.repa_lambda", default=0.0)) == 0:
        return None
    if dataset.repa_feature_contract is None:
        raise RuntimeError("REPA is enabled but the training dataset has no validated teacher cache")
    return {
        "lambda": float(model_cfg.model.repa_lambda),
        "schedule": "fixed from the first update",
        "student_layer_zero_based": int(model_cfg.model.arch.repa_layer),
        "teacher_layer": int(model_cfg.datasets.repa_teacher_layer),
        "projector": "768 -> 2048 -> 2048 -> 768, SiLU",
        "alignment": "linear interpolation of each unpadded 50-Hz target to valid 40-Hz latent length",
        "loss": "mean 1-cosine on the flow-matching generation mask only",
        "inference": "projector weights load strictly but the auxiliary head is not called",
        "teacher_cache": dataset.repa_feature_contract,
    }


@hydra.main(version_base="1.3", config_path=str(files("aligndit").joinpath("config")), config_name="finetune_voxdub_repa")
def main(model_cfg):
    validate_voxdub_config_ready(model_cfg)
    set_seed(int(model_cfg.seed))
    model_cls = hydra.utils.get_class(f"aligndit.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    audio_cfg = model_cfg.model.audio_representation
    temporal_band_enabled = validate_fixed_band_training_config(model_cfg)
    repa_metadata = validate_repa_training_config(model_cfg)
    repa_lambda = float(OmegaConf.select(model_cfg, "model.repa_lambda", default=0.0))
    if model_cfg.ckpts.log_samples:
        raise ValueError("Use the Semantic-VAE inference entry for samples; inherited mel sample logging is unsupported")
    speaker_dim = int(model_arc.speaker_dim)
    if speaker_dim != 192 or speaker_dim != int(model_cfg.datasets.speaker_embedding_dim):
        raise ValueError("CAM++ model and dataset must both use speaker_embedding_dim=192")
    speaker_metadata = validate_speaker_cache_metadata(
        model_cfg.datasets.speaker_embedding_cache_dir,
        expected_dim=speaker_dim,
        model_id=model_cfg.datasets.speaker_embedding_model_id,
        checkpoint_sha256=model_cfg.datasets.speaker_embedding_checkpoint_sha256,
    )

    if float(model_cfg.optim.learning_rate) != 5e-5:
        raise RuntimeError("Direct-C2 CTC-warmup experiment requires the requested global learning rate 5e-5")
    ctc_lambda = float(model_cfg.model.ctc_lambda)
    if not math.isfinite(ctc_lambda) or ctc_lambda <= 0:
        raise RuntimeError("Direct-C2 CTC-warmup experiment requires a finite positive ctc_lambda")
    if int(model_cfg.model.ctc_warmup_start) != 10_000 or int(model_cfg.model.ctc_warmup_end) != 30_000:
        raise RuntimeError("Direct-C2 CTC-warmup experiment requires start=10000 and end=30000")

    vocab_char_map, vocab_size = get_tokenizer(model_cfg.datasets.vocab_path, "custom")
    exp_name = f"{model_cfg.model.name}_{audio_cfg.name}_{model_cfg.datasets.name}_{model_cfg.model.tokenizer}"

    model = CFM_VT(
        transformer=model_cls(
            **model_arc,
            text_num_embeds=vocab_size,
            mel_dim=audio_cfg.channels,
        ),
        mel_spec_module=PrecomputedAudioRepresentation(
            n_channels=audio_cfg.channels,
            target_sample_rate=audio_cfg.sample_rate,
            hop_length=audio_cfg.hop_length,
        ),
        num_channels=audio_cfg.channels,
        vocab_char_map=vocab_char_map,
        audio_video_ratio=model_arc.audio_video_ratio,
        ctc_lambda=model_cfg.model.ctc_lambda,
        repa_lambda=repa_lambda,
    )

    blocks = model.transformer.transformer_blocks[:MM_LAYERS]
    if len(blocks) != MM_LAYERS or any(block.video_text_interaction is not False for block in blocks):
        raise RuntimeError(f"The V/T ablation must be active in all {MM_LAYERS} joint blocks")
    print(f"Verified {MM_LAYERS} joint blocks: A reads A/V/T, V reads A/V, T reads A/T. "
          f"Remaining {model_arc.depth - MM_LAYERS} blocks are audio only. Only save at step 150000.")
    trainer_cls = SemanticVaeFixedBandTrainer if temporal_band_enabled else SemanticVaeDirectC2SpeakerTrainer
    trainer = trainer_cls(
        model,
        epochs=model_cfg.optim.epochs,
        learning_rate=model_cfg.optim.learning_rate,
        num_warmup_updates=model_cfg.optim.num_warmup_updates,
        save_per_updates=model_cfg.ckpts.save_per_updates,
        keep_last_n_checkpoints=model_cfg.ckpts.keep_last_n_checkpoints,
        checkpoint_path=model_cfg.ckpts.save_dir,
        batch_size_per_gpu=model_cfg.datasets.batch_size_per_gpu,
        batch_size_type=model_cfg.datasets.batch_size_type,
        max_samples=model_cfg.datasets.max_samples,
        grad_accumulation_steps=model_cfg.optim.grad_accumulation_steps,
        max_grad_norm=model_cfg.optim.max_grad_norm,
        logger=model_cfg.ckpts.logger,
        wandb_project="AlignDiT",
        wandb_run_name=exp_name,
        wandb_resume_id=None,
        last_per_updates=model_cfg.ckpts.last_per_updates,
        log_samples=model_cfg.ckpts.log_samples,
        bnb_optimizer=model_cfg.optim.bnb_optimizer,
        mel_spec_type=audio_cfg.name,
        is_local_vocoder=False,
        local_vocoder_path="",
        model_cfg_dict=OmegaConf.to_container(model_cfg, resolve=True),
        ema_kwargs=model_cfg.ema,
        parent_contract_path=model_cfg.ckpts.parent_contract_path,
        expected_parent_sha256=model_cfg.ckpts.expected_parent_sha256,
        expected_parent_size=model_cfg.ckpts.expected_parent_size,
        expected_parent_contract_sha256=model_cfg.ckpts.expected_parent_contract_sha256,
        expected_parent_update=model_cfg.ckpts.expected_parent_update,
        initialization_mode=model_cfg.ckpts.get("initialization_mode", "s2c"),
        ctc_target_lambda=model_cfg.model.ctc_lambda,
        ctc_warmup_start=model_cfg.model.ctc_warmup_start,
        ctc_warmup_end=model_cfg.model.ctc_warmup_end,
    )
    trainer.run_until_update = int(model_cfg.optim.run_until_update)
    set_seed(int(model_cfg.seed) + trainer.accelerator.process_index)
    train_dataset = dataset_from_config(model_cfg)
    if trainer.is_main:
        save_dir = Path(model_cfg.ckpts.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        contract = {
            "experiment": str(model_cfg.model.name),
            "project_dir": str(Path.cwd()),
            "config": OmegaConf.to_container(model_cfg, resolve=True),
            "speaker_cache_metadata": speaker_metadata,
            "initialization": (
                f"LibriTTS 50k EMA, all 18 audio paths and first {MM_LAYERS} text/video branches, "
                "vocabulary rows remapped, fresh REPA head and optimizer, carry parent EMA step"
            ),
            "speaker_condition": (
                f"L2 CAM++ -> LibriTTS-pretrained bias-free Linear(192,768), zero-based blocks {MM_LAYERS}..17"
            ),
            "seed": int(model_cfg.seed),
            "tensorboard_logdir": str(Path("runs", exp_name).resolve()),
        }
        if repa_metadata is not None:
            contract["repa_cache_metadata"] = repa_metadata
            contract["repa"] = make_repa_contract(model_cfg, train_dataset)
        if temporal_band_enabled:
            contract["temporal_band"] = make_fixed_band_contract(model_arc, model.transformer.temporal_band)
        contract_path = save_dir / "speaker_training_contract.json"
        if contract_path.exists():
            previous = json.loads(contract_path.read_text())
            if previous != contract:
                raise RuntimeError(f"Refusing to reuse a checkpoint directory with a different contract: {save_dir}")
        else:
            contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n")

    if trainer.is_main:
        print(
            "VoxDub80h train split validated: "
            f"records={len(train_dataset)}, CTC feasible={train_dataset.ctc_feasible_count}, "
            f"CTC zero_infinity-only={train_dataset.ctc_infeasible_count}; "
            f"ctc_lambda=0 through update {model_cfg.model.ctc_warmup_start}, "
            f"linear to {model_cfg.model.ctc_lambda} at update {model_cfg.model.ctc_warmup_end}; "
            f"repa_lambda={repa_lambda}",
            flush=True,
        )
    trainer.finetune(
        model_cfg.ckpts.pretrained_path,
        train_dataset,
        num_workers=model_cfg.datasets.num_workers,
        resumable_with_seed=int(model_cfg.seed),
    )


if __name__ == "__main__":
    main()

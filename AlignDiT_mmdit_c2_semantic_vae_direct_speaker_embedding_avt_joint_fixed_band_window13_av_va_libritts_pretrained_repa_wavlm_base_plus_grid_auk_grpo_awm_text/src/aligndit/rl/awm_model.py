"""Same- and cross-utterance ODE rollouts and endpoint matching for AlignDiT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aligndit.model.grid_dataset import NORMALIZATION_SHA256, VOCAB_SHA256
from aligndit.script.eval.grid_eval_inputs import artifact_path, make_sampling_inputs, validate_receipt
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import (
    build_model,
    load_composed_config,
    load_normalization,
)
from aligndit.script.eval.semantic_vae_decoder import (
    HOP_LENGTH,
    LATENT_DIM,
    SAMPLE_RATE,
    load_semantic_vae_decoder,
    read_json_object,
    sha256_file,
)
from f5_tts.model.utils import list_str_to_idx


CONFIG_NAME = "finetune_grid.yaml"
BASE_UPDATE = 100_000
CHECKPOINT_SHA256 = "c39c66a7484c15974597df7ed038b499018bf4a9c74aa3f2848f8d0f3c6b3937"
TRAIN_MANIFEST_SHA256 = "46532a02d9d9ef03127aa358bab4788640575f19b3d11efc850086ef107298e7"
CACHE_NAME = "GRID_svae1000k_sample_seed666_fp32"
S2_TEXT_CONDITIONING = "target-only"


def default_checkpoint(data_root):
    config = load_composed_config(Path(__file__).resolve().parents[1] / "config" / CONFIG_NAME)
    parent_project = Path(__file__).resolve().parents[4] / (
        "AlignDiT_mmdit_c2_semantic_vae_direct_speaker_embedding_avt_joint_fixed_"
        "band_window13_av_va_libritts_pretrained_repa_wavlm_base_plus_grid_auk"
    )
    return parent_project / "runs/checkpoints" / Path(config.ckpts.save_dir).name / "model_100000.pt"


@dataclass
class DubbingCondition:
    target_key: str
    reference_key: str
    target_text: str
    target_audio: Path
    reference_audio: Path
    prompt: torch.Tensor
    video: torch.Tensor
    speaker: torch.Tensor
    tokens: torch.Tensor
    prompt_frames: int
    target_frames: int
    target_samples: int


class AWMSource:
    def __init__(self, cache, device, model, decoder, mean, std, records, extraction_sha256):
        self.cache = cache
        self.device = device
        self.model = model
        self.decoder = decoder
        self.mean = mean
        self.std = std
        self.mean_tensor = torch.from_numpy(mean).to(device)
        self.std_tensor = torch.from_numpy(std).to(device)
        self.records = records
        self.extraction_sha256 = extraction_sha256

    def condition(self, pair: dict) -> DubbingCondition:
        target = self.records[pair["target_key"]]
        reference = self.records[pair["reference_key"]]
        protocol = pair.get("protocol", "s2")
        same = target["utterance_key"] == reference["utterance_key"]
        if (protocol not in ("s1", "s2") or same != (protocol == "s1")
                or target["speaker"] != reference["speaker"]
                or (not same and target["text"] == reference["text"])
                or target["text"] != pair["target_text"]):
            raise ValueError(f"Invalid GRID {protocol} pair: {pair}")
        for record, stage in ((reference, "latent"), (reference, "speaker"), (target, "video")):
            if not validate_receipt(self.cache, record, stage, self.extraction_sha256):
                raise ValueError(f"Missing GRID {stage} receipt for {record['utterance_key']}")
        latent = np.load(artifact_path(self.cache, reference, "latent"), allow_pickle=False)
        video = np.load(artifact_path(self.cache, target, "video"), allow_pickle=False)
        speaker = np.load(artifact_path(self.cache, reference, "speaker"), allow_pickle=False)
        samples = int(target["source_video_frames"]) * SAMPLE_RATE // 25
        if (samples != target["original_num_samples"]
                or len(video) != (samples + HOP_LENGTH - 1) // HOP_LENGTH):
            raise ValueError(f"Invalid GRID video timebase: {target['utterance_key']}")
        prompt, target_video, prompt_frames, target_frames = make_sampling_inputs(
            latent, video, self.mean, self.std,
        )
        return DubbingCondition(
            target_key=target["utterance_key"], reference_key=reference["utterance_key"],
            target_text=target["text"], target_audio=artifact_path(self.cache, target, "audio"),
            reference_audio=artifact_path(self.cache, reference, "audio"),
            prompt=torch.from_numpy(prompt).to(self.device)[None],
            video=torch.from_numpy(target_video).to(self.device)[None],
            speaker=torch.from_numpy(speaker).to(self.device)[None],
            tokens=list_str_to_idx([target["text"]], self.model.vocab_char_map).to(self.device),
            prompt_frames=prompt_frames, target_frames=target_frames, target_samples=samples,
        )

    @torch.no_grad()
    def decode(self, endpoint: torch.Tensor, condition: DubbingCondition) -> torch.Tensor:
        frames = condition.target_frames
        target = endpoint.float()
        if target.shape != (1, frames, LATENT_DIM):
            raise ValueError(f"Invalid target interval: {target.shape}")
        waveform = self.decoder((target * self.std_tensor + self.mean_tensor).transpose(1, 2))
        if waveform.shape != (1, 1, frames * HOP_LENGTH) or not torch.isfinite(waveform).all():
            raise ValueError(f"Invalid GRID target waveform for {condition.target_key}")
        return waveform[0, 0, :condition.target_samples].float().cpu().contiguous()

    @torch.no_grad()
    def rollout(self, condition: DubbingCondition, seed: int, nfe: int = 32):
        target, trajectory = self.model.sample(
            cond=condition.prompt, lens=[condition.prompt_frames],
            duration=condition.target_frames, text=condition.tokens, video=condition.video,
            speaker_embedding=condition.speaker, steps=nfe, cfg_strength=5.0,
            cfg_strength_v=2.0, sway_sampling_coef=-1.0, use_epss=True, seed=seed,
        )
        # AuK integrates B alone. Release the solver history before decoding.
        endpoint = target.detach().clone()
        del target, trajectory
        if not torch.isfinite(endpoint).all():
            raise FloatingPointError(f"Nonfinite ODE endpoint for {condition.target_key}, seed={seed}")
        return endpoint, self.decode(endpoint, condition)

    def loss(self, endpoint, condition: DubbingCondition, reference, seed: int, k: int):
        if k < 1:
            raise ValueError("k must be positive")
        length = condition.target_frames
        if endpoint.shape != (1, length, LATENT_DIM):
            raise ValueError(f"Expected [1,{length},{LATENT_DIM}] endpoint, got {tuple(endpoint.shape)}")
        model = self.model
        if model.training or reference.training:
            raise ValueError("AWM compares both velocity fields in eval mode with gradients on the online field")
        generator = torch.Generator(device=self.device).manual_seed(seed)
        endpoint = endpoint.detach().to(device=self.device, dtype=torch.float32)
        times = torch.rand((k,), device=self.device, generator=generator)
        noise = torch.randn((k, length, LATENT_DIM), device=self.device, generator=generator)
        x = torch.lerp(noise, endpoint, times[:, None, None])
        target_mask = torch.ones((k, length), device=self.device, dtype=torch.bool)
        tokens = condition.tokens.expand(k, -1)
        fixed = model._paired_condition(
            condition.prompt.expand(k, -1, -1), None, target_mask,
            tokens, (tokens != -1).sum(dim=1), condition.video.expand(k, -1, -1), None,
        )
        inputs = dict(
            x=F.pad(x, (0, 0, fixed["prefix_width"], 0)), time=times, **fixed,
            speaker_embedding=condition.speaker.expand(k, -1), cache=False,
        )
        with torch.no_grad():
            frozen = reference.transformer(**inputs)[0]
        # Keep all K probes in one forward while fitting the longest utterances
        # on a 24-GiB worker with the reference, EMA and Adam states resident.
        # Rollout and frozen-reference execution do not need activation storage.
        transformer = model.transformer
        prior_checkpointing = transformer.checkpoint_activations
        transformer.checkpoint_activations = True
        try:
            velocity = transformer(**inputs)[0].float()
        finally:
            transformer.checkpoint_activations = prior_checkpointing
        if frozen.shape != noise.shape or velocity.shape != noise.shape:
            raise ValueError("Expected velocities over B frames alone")
        target = endpoint - noise
        return F.mse_loss(velocity, target), F.mse_loss(velocity, frozen.float())


def build_source(data_root: Path, device: torch.device, checkpoint=None) -> AWMSource:
    data_root = Path(data_root).resolve(strict=True)
    device = torch.device(device)
    config_path = Path(__file__).resolve().parents[1] / "config" / CONFIG_NAME
    config = load_composed_config(config_path)
    cache = data_root / CACHE_NAME
    normalization = Path(config.datasets.normalization_path)
    checkpoint = Path(checkpoint) if checkpoint is not None else default_checkpoint(data_root)
    manifest = cache / "manifests/train.jsonl"
    for path, digest in (
        (checkpoint, CHECKPOINT_SHA256), (manifest, TRAIN_MANIFEST_SHA256),
        (normalization, NORMALIZATION_SHA256), (config.datasets.vocab_path, VOCAB_SHA256),
    ):
        if sha256_file(path) != digest:
            raise ValueError(f"Invalid GRID parent checkpoint or data hash: {path}")
    complete = read_json_object(cache / "complete.json")
    if (not complete["complete"] or complete["dataset"] != "GRID" or complete["invalid"]
            or complete["missing"] or complete["selection"] != {"mode": "full"}):
        raise ValueError("Expected the complete audited GRID cache")
    with manifest.open() as lines:
        records = {row["utterance_key"]: row for row in map(json.loads, lines)}
    if len(records) != complete["split_counts"]["train"] or any(row["split"] != "train" for row in records.values()):
        raise ValueError("Invalid GRID training manifest")
    mean, std, _ = load_normalization(normalization)
    workspace = config_path.parents[5]
    decoder, _ = load_semantic_vae_decoder(
        repo=workspace / "papers_codes/Semantic-VAE",
        checkpoint_root=workspace / "Semantic-VAE/semantic_vae_1000k",
        cache_spec=read_json_object(cache / "state/latents/spec.json"),
        device=device,
    )
    # This BigVGAN checkpoint has a first-call CUDA numerical transient.
    # Prime it before the first scored candidate, including after a restart.
    if device.type == "cuda":
        with torch.no_grad():
            decoder(torch.zeros(1, LATENT_DIM, 64, device=device))
    model = build_model(config_path, checkpoint, BASE_UPDATE, device)
    transformer = model.transformer.requires_grad_(True)
    # The historical VideoEmbedding registered an nn.Parameter as a buffer.
    # Moving it to CUDA creates a non-leaf CopyBackward tensor, which cannot
    # be copied into the fixed reference or EMA and has no optimizer entry.
    transformer.video_embed.vid_null_emb = transformer.video_embed.vid_null_emb.detach()
    transformer.projectors_ctc.requires_grad_(False)
    transformer.repa_projector.requires_grad_(False)
    # Only the supervised path consumes CTC outputs. Leave its modules and
    # state_dict intact for the original strict EMA evaluator.
    transformer.layer_map_ctc = {}
    return AWMSource(cache, device, model, decoder, mean, std, records, complete['extraction_sha256'])

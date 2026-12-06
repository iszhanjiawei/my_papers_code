"""Same- and cross-utterance ODE rollouts and endpoint matching for AlignDiT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aligndit.model.grid_dataset import NORMALIZATION_SHA256, VOCAB_SHA256
from aligndit.script.eval.grid_eval_inputs import artifact_path, validate_receipt
from aligndit.script.eval.infer_grid_s2 import sampling_inputs
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import (
    build_model,
    historical_setting1_text,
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
CHECKPOINT_SHA256 = "3d4b947651940fb92ac1a73951e45359029e8ce6b97b97900fac3fb101c1e76a"
TRAIN_MANIFEST_SHA256 = "46532a02d9d9ef03127aa358bab4788640575f19b3d11efc850086ef107298e7"
CACHE_NAME = "GRID_svae1000k_sample_seed666_fp32"
S2_TEXT_CONDITIONING = "target-only"


def default_checkpoint(data_root):
    config = load_composed_config(Path(__file__).resolve().parents[1] / "config" / CONFIG_NAME)
    return Path(data_root) / "ckpts" / (Path(config.ckpts.save_dir).name + "_100k") / "model_100000.pt"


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
        if same:
            text = historical_setting1_text(target["text"])
            prompt = (latent - self.mean) / self.std
            full_video = np.concatenate((np.zeros_like(video), video))
            prompt_frames, target_frames = len(latent), len(video)
        else:
            text, (prompt, full_video, prompt_frames, target_frames, _) = sampling_inputs(
                latent, video, reference["text"], target["text"], self.mean, self.std,
                mode=S2_TEXT_CONDITIONING,
            )
        return DubbingCondition(
            target_key=target["utterance_key"], reference_key=reference["utterance_key"],
            target_text=target["text"], target_audio=artifact_path(self.cache, target, "audio"),
            reference_audio=artifact_path(self.cache, reference, "audio"),
            prompt=torch.from_numpy(prompt).to(self.device)[None],
            video=torch.from_numpy(full_video).to(self.device)[None],
            speaker=torch.from_numpy(speaker).to(self.device)[None],
            tokens=list_str_to_idx([text], self.model.vocab_char_map).to(self.device),
            prompt_frames=prompt_frames, target_frames=target_frames, target_samples=samples,
        )

    @torch.no_grad()
    def decode(self, endpoint: torch.Tensor, condition: DubbingCondition) -> torch.Tensor:
        start, frames = condition.prompt_frames, condition.target_frames
        target = endpoint[:, start : start + frames].float()
        if target.shape != (1, frames, LATENT_DIM):
            raise ValueError(f"Invalid target interval: {target.shape}")
        waveform = self.decoder((target * self.std_tensor + self.mean_tensor).transpose(1, 2))
        if waveform.shape != (1, 1, frames * HOP_LENGTH) or not torch.isfinite(waveform).all():
            raise ValueError(f"Invalid GRID target waveform for {condition.target_key}")
        return waveform[0, 0, :condition.target_samples].float().cpu().contiguous()

    @torch.no_grad()
    def rollout(self, condition: DubbingCondition, seed: int, nfe: int = 32):
        # One candidate per call. The original sampler uses the default RNG;
        # isolate it so a rollout cannot alter subsequent optimizer/probe noise.
        cuda_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            if cuda_devices:
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(seed)
            else:
                torch.random.default_generator.manual_seed(seed)
            _, trajectory = self.model.sample(
                cond=condition.prompt,
                text=condition.tokens,
                duration=condition.video.shape[1],
                video=condition.video,
                speaker_embedding=condition.speaker,
                steps=nfe,
                cfg_strength=5.0,
                cfg_strength_v=2.0,
                sway_sampling_coef=-1.0,
                use_epss=True,
            )
        # The sampler only overwrites the returned audio prompt after integration.
        # Copy the pre-overwrite endpoint so no trajectory storage is retained.
        endpoint = trajectory[-1].detach().clone()
        del trajectory
        if not torch.isfinite(endpoint).all():
            raise FloatingPointError(f"Nonfinite ODE endpoint for {condition.target_key}, seed={seed}")
        return endpoint, self.decode(endpoint, condition)

    def loss(self, endpoint, condition: DubbingCondition, reference, seed: int, k: int):
        if k < 1:
            raise ValueError("k must be positive")
        # S1's CFM sampler may extend the audio to fit its duplicated text
        # while keeping the original two-segment video. S2 pads both upfront.
        length = min(4096, max(condition.video.shape[1], condition.tokens.shape[1] + 1))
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
        start = condition.prompt_frames
        stop = start + condition.target_frames
        prompt_mask = torch.arange(length, device=self.device)[None] < start
        # The sampler treats an optional text-extension tail as generated, but
        # neither the terminal audio reward nor the matching loss includes it.
        inputs = dict(
            x=x,
            time=times,
            cond=F.pad(condition.prompt, (0, 0, 0, length - start)).expand(k, -1, -1),
            text=condition.tokens.expand(k, -1),
            text_mask=(condition.tokens != -1).expand(k, -1),
            video=condition.video.expand(k, -1, -1),
            complementary_mask=prompt_mask[:, :condition.video.shape[1]].expand(k, -1),
            generation_mask=(~prompt_mask).expand(k, -1),
            speaker_embedding=condition.speaker.expand(k, -1),
            cache=False,
        )
        with torch.no_grad():
            frozen = reference.transformer(**inputs)[0][:, start:stop]
        # Keep all K probes in one forward while fitting the longest utterances
        # on a 24-GiB worker with the reference, EMA and Adam states resident.
        # Rollout and frozen-reference execution do not need activation storage.
        transformer = model.transformer
        prior_checkpointing = transformer.checkpoint_activations
        transformer.checkpoint_activations = True
        try:
            velocity = transformer(**inputs)[0][:, start:stop].float()
        finally:
            transformer.checkpoint_activations = prior_checkpointing
        target = endpoint[:, start:stop] - noise[:, start:stop]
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

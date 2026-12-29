"""Same- and cross-utterance ODE rollouts and endpoint matching for AlignDiT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aligndit.model.speaker_embedding import load_speaker_embedding, validate_speaker_cache_metadata
from aligndit.script.eval.infer_setting2_dubbing import geometry, model_text
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import (
    build_model,
    historical_setting1_text,
    load_composed_config,
    load_normalization,
    validate_record_arrays,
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


CONFIG_NAME = "finetune_celebvdub_repa.yaml"
PARENT_RUN = (
    "AlignDiT_MMDiT_c2_svae_speaker_avt_joint_fixed_band_window13_av_va_libritts_pretrained_"
    "repa_wavlm_base_plus_ctc003_warmup10k30k_rerun_20261206_230231_40hz_CelebVDub_char"
)
CHECKPOINT_SHA256 = "39a15525e4b448e2cf441f2430b94fb074905fc11d51c0c09dd6b5c55590a4a9"


def source_checkpoint(data_root: Path) -> Path:
    return Path(data_root) / "ckpts" / PARENT_RUN / "model_150000.pt"


def ensure_checkpoint_contract(data_root: Path, output_checkpoints_dir: Path):
    """Keep the fixed AV+VA geometry sidecar with all exported RL weights."""
    name = "speaker_training_contract.json"
    contract = source_checkpoint(data_root).with_name(name).read_bytes()
    output_checkpoints_dir.mkdir(parents=True, exist_ok=True)
    dest = output_checkpoints_dir / name
    if dest.exists():
        if dest.read_bytes() != contract:
            raise ValueError(f"Existing checkpoint contract differs from the parent: {dest}")
    else:
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_bytes(contract)
        tmp.replace(dest)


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
    mouth: Path | None = None


class AWMSource:
    def __init__(self, data_root, device, model, decoder, mean, std, records):
        self.data_root = data_root
        self.device = device
        self.model = model
        self.decoder = decoder
        self.mean = mean
        self.std = std
        self.mean_tensor = torch.from_numpy(mean).to(device)
        self.std_tensor = torch.from_numpy(std).to(device)
        self.records = records
        self.cache = data_root / "CelebVDub_svae1000k_sample_seed666_fp32"
        self.celeb = data_root / "CelebVDub"

    def condition(self, pair: dict) -> DubbingCondition:
        if pair["target_key"].startswith("speakervid/"):
            from aligndit.rl.speakervid_condition import condition

            return condition(self, pair)
        target = self.records[pair["target_key"]]
        reference = self.records[pair["reference_key"]]
        protocol = pair.get("protocol", "s2")
        same = target["utterance_key"] == reference["utterance_key"]
        if "ref_regime" in pair:
            from aligndit.rl.cross_equal import validate

            validate(target, reference, pair)
        elif protocol not in ("s1", "s2") or same != (protocol == "s1") or target["video_id"] != reference["video_id"]:
            raise ValueError(f"Invalid {protocol} conditioning pair: {target['utterance_key']}, {reference['utterance_key']}")
        reference_audio = self.celeb / "audio" / reference["audio_relative_path"]
        speaker = load_speaker_embedding(
            reference_audio, self.celeb / "campplus_spk_emb_zh_en_16k", audio_root=self.celeb / "audio"
        )
        if protocol == "s1":
            latent, video = validate_record_arrays(target, self.cache, self.mean, self.std)
            prompt = torch.from_numpy(latent).unsqueeze(0).to(self.device)
            target_video = torch.from_numpy(video).to(self.device)
            full_video = torch.cat((torch.zeros_like(target_video), target_video)).unsqueeze(0)
            text = historical_setting1_text(target["text"])
            prompt_frames = target_frames = int(target["latent_frames"])
            samples = int(target["original_num_samples"])
        else:
            prompt, full_video, text, prompt_frames, target_frames, samples = self._cross_inputs(target, reference)
        return DubbingCondition(
            target_key=target["utterance_key"],
            reference_key=reference["utterance_key"],
            target_text=target["text"].strip().lower(),
            target_audio=self.celeb / "audio" / target["audio_relative_path"],
            reference_audio=reference_audio,
            prompt=prompt,
            video=full_video,
            speaker=speaker.to(self.device)[None],
            tokens=list_str_to_idx([text], self.model.vocab_char_map).to(self.device),
            prompt_frames=prompt_frames,
            target_frames=target_frames,
            target_samples=samples,
        )

    def _cross_inputs(self, target, reference):
        latent = np.load(self.cache / reference["latent_relative_path"], allow_pickle=False)
        if latent.shape != (reference["latent_frames"], LATENT_DIM) or latent.dtype != np.float32:
            raise ValueError(f"Invalid reference posterior for {reference['utterance_key']}")
        # The 40-Hz train cache used the GT audio length. Dubbing derives the
        # geometry solely from native 25-Hz video, as in the Setting 2 evaluator.
        video25 = np.load(self.celeb / "avhubert_video_feat" / target["video_relative_path"], allow_pickle=False)
        if video25.shape != (target["video_frames_25hz"], 1024) or not len(video25):
            raise ValueError(f"Invalid video-only features for {target['utterance_key']}")
        samples = len(video25) * SAMPLE_RATE // 25
        target_frames = (samples + HOP_LENGTH - 1) // HOP_LENGTH
        video = F.interpolate(
            torch.from_numpy(video25).float().T[None], size=target_frames, mode="linear", align_corners=False
        )[0].T.numpy()
        target_text = target["text"].strip().lower()
        text = model_text(reference["text"].strip().lower(), target_text)
        prompt, full_video, prompt_frames, _, _ = geometry(latent, video, text, self.mean, self.std)
        return (torch.from_numpy(prompt).to(self.device)[None], torch.from_numpy(full_video).to(self.device)[None],
                text, prompt_frames, target_frames, samples)

    @torch.no_grad()
    def decode(self, endpoint: torch.Tensor, condition: DubbingCondition) -> torch.Tensor:
        start, frames = condition.prompt_frames, condition.target_frames
        target = endpoint[:, start:start + frames].float()
        if target.shape != (1, frames, LATENT_DIM):
            raise ValueError(f"Invalid target interval for {condition.target_key}")
        waveform = self.decoder((target * self.std_tensor + self.mean_tensor).transpose(1, 2))
        if waveform.shape != (1, 1, frames * HOP_LENGTH) or not torch.isfinite(waveform).all():
            raise ValueError(f"Invalid decoded waveform for {condition.target_key}")
        if not 0 < condition.target_samples <= frames * HOP_LENGTH:
            raise ValueError(f"Invalid target duration for {condition.target_key}")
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


def build_source(data_root: Path, device: torch.device) -> AWMSource:
    data_root = Path(data_root).resolve(strict=True)
    device = torch.device(device)
    config_path = Path(__file__).resolve().parents[1] / "config" / CONFIG_NAME
    config = load_composed_config(config_path)
    cache = data_root / "CelebVDub_svae1000k_sample_seed666_fp32"
    normalization = data_root / "LibriSpeech_svae1000k_sample_seed666_fp32/state/latents/train_normalization.json"
    checkpoint = source_checkpoint(data_root)
    manifest = cache / "manifests/train.jsonl"
    for path, digest in (
        (checkpoint, CHECKPOINT_SHA256),
        (manifest, config.datasets.expected_manifest_sha256),
        (normalization, config.datasets.expected_normalization_sha256),
    ):
        if sha256_file(path) != digest:
            raise ValueError(f"Invalid source checkpoint or data hash: {path}")
    validate_speaker_cache_metadata(
        data_root / "CelebVDub/campplus_spk_emb_zh_en_16k",
        model_id=config.datasets.speaker_embedding_model_id,
        checkpoint_sha256=config.datasets.speaker_embedding_checkpoint_sha256,
    )
    with manifest.open() as lines:
        records = {row["utterance_key"]: row for row in map(json.loads, lines)}
    if len(records) != config.datasets.expected_record_count:
        raise ValueError("Training manifest count differs from the source model")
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
    model = build_model(config_path, checkpoint, 150000, device)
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
    return AWMSource(data_root, device, model, decoder, mean, std, records)

"""Cross-speaker short-prompt ODE rollouts and endpoint matching for VoxDub AlignDiT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aligndit.model.speaker_embedding import load_speaker_embedding, validate_speaker_cache_metadata
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import (
    build_model,
    load_composed_config,
    load_normalization,
)
from aligndit.script.eval.infer_setting2_dubbing import geometry, model_text
from aligndit.script.eval.semantic_vae_decoder import (
    HOP_LENGTH,
    LATENT_DIM,
    load_semantic_vae_decoder,
    read_json_object,
    sha256_file,
)
from f5_tts.model.utils import list_str_to_idx


CONFIG_NAME = "finetune_voxdub_repa.yaml"
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / CONFIG_NAME
CHECKPOINT_SHA256 = "e18fd58f4694b8c03f8c0dbfcd3c8cfda78cc99a2ef9fe88015af8d02c537e1e"


def source_checkpoint() -> Path:
    config = load_composed_config(CONFIG_PATH)
    return Path(config.ckpts.save_dir) / "model_150000.pt"


def ensure_checkpoint_contract(output_checkpoints_dir: Path):
    """Keep the fixed AV+VA geometry sidecar with all exported RL weights."""
    name = "speaker_training_contract.json"
    contract = source_checkpoint().with_name(name).read_bytes()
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
    mouth: Path
    prompt: torch.Tensor
    video: torch.Tensor
    speaker: torch.Tensor
    tokens: torch.Tensor
    prompt_frames: int
    target_frames: int
    target_samples: int


class AWMSource:
    def __init__(self, cache, device, model, decoder, mean, std, records):
        self.cache = cache
        self.dataset = cache.parent.parent
        self.device = device
        self.model = model
        self.decoder = decoder
        self.mean = mean
        self.std = std
        self.mean_tensor = torch.from_numpy(mean).to(device)
        self.std_tensor = torch.from_numpy(std).to(device)
        self.records = records

    def condition(self, pair: dict) -> DubbingCondition:
        """Use only independently screened, same-split cross-speaker short prompts."""
        from aligndit.rl.cross_speaker import validate_cross_pair

        if pair["target_key"].startswith("speakervid/"):
            from aligndit.rl.speakervid_condition import condition

            return condition(self, pair)
        target = self.records[pair["target_key"]]
        reference = self.records[pair["reference_key"]]
        if pair.get("protocol", "s2") != "s2":
            raise ValueError("Cross Speaker Short requires Setting 2")
        validate_cross_pair(target, reference, pair)
        # CAM++ mirrors the logical {split}/{video}/{segment} key. Media uses
        # a separate media/{split}/audio/{video}/{segment} layout.
        camp = Path(reference["short_camp_root"]) if pair.get("ref_regime") == "short" else self.cache / "camp"
        speaker = load_speaker_embedding(reference["audio_relative_path"], camp, audio_root=".")
        latent = np.load(self.cache / reference["latent_relative_path"], allow_pickle=False)
        video = np.load(self.cache / target["video_40hz_relative_path"], allow_pickle=False)
        if (
            latent.shape != (reference["latent_frames"], LATENT_DIM)
            or latent.dtype != np.float32
            or not np.isfinite(latent).all()
        ):
            raise ValueError(f"Invalid reference posterior for {reference['utterance_key']}")
        if video.shape != (target["latent_frames"], 1024) or video.dtype != np.float32 or not np.isfinite(video).all():
            raise ValueError(f"Invalid target video for {target['utterance_key']}")
        samples = target["num_samples"]
        if samples <= 0 or len(video) != (samples + HOP_LENGTH - 1) // HOP_LENGTH:
            raise ValueError(f"Invalid 40-Hz alignment for {target['utterance_key']}")
        text = model_text(reference["text"], target["text"])
        prompt, full_video, prompt_frames, target_frames, _ = geometry(latent, video, text, self.mean, self.std)
        if len(full_video) > 480:
            raise ValueError("Text extension exceeds the 12 s policy context")
        return DubbingCondition(
            target_key=target["utterance_key"],
            reference_key=reference["utterance_key"],
            target_text=target["text"],
            target_audio=self.dataset / target["media_audio"],
            reference_audio=self.dataset / reference["media_audio"],
            mouth=self.dataset / target["media_mouth"],
            prompt=torch.from_numpy(prompt)[None].to(self.device),
            video=torch.from_numpy(full_video)[None].to(self.device),
            speaker=speaker.to(self.device)[None],
            tokens=list_str_to_idx([text], self.model.vocab_char_map).to(self.device),
            prompt_frames=prompt_frames,
            target_frames=target_frames,
            target_samples=samples,
        )

    @torch.no_grad()
    def decode(self, endpoint: torch.Tensor, condition: DubbingCondition) -> torch.Tensor:
        start, frames = condition.prompt_frames, condition.target_frames
        target = endpoint[:, start : start + frames].float()
        if target.shape != (1, frames, LATENT_DIM):
            raise ValueError(f"Invalid target interval for {condition.target_key}")
        waveform = self.decoder((target * self.std_tensor + self.mean_tensor).transpose(1, 2))
        if waveform.shape != (1, 1, frames * HOP_LENGTH) or not torch.isfinite(waveform).all():
            raise ValueError(f"Invalid decoded waveform for {condition.target_key}")
        if not 0 < condition.target_samples <= frames * HOP_LENGTH:
            raise ValueError(f"Invalid target duration for {condition.target_key}")
        return waveform[0, 0, : condition.target_samples].float().cpu().contiguous()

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
        # geometry() includes any text-extension tail in the sampling context.
        length = condition.video.shape[1]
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
        inputs = {
            "x": x,
            "time": times,
            "cond": F.pad(condition.prompt, (0, 0, 0, length - start)).expand(k, -1, -1),
            "text": condition.tokens.expand(k, -1),
            "text_mask": (condition.tokens != -1).expand(k, -1),
            "video": condition.video.expand(k, -1, -1),
            "complementary_mask": prompt_mask[:, : condition.video.shape[1]].expand(k, -1),
            "generation_mask": (~prompt_mask).expand(k, -1),
            "speaker_embedding": condition.speaker.expand(k, -1),
            "cache": False,
        }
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


def build_source(data_root: Path, device: torch.device, records: dict) -> AWMSource:
    """Load VoxDub 150k EMA and the Semantic-VAE decoder used for its latent cache."""
    device = torch.device(device)
    config = load_composed_config(CONFIG_PATH)
    datasets = config.datasets
    cache = Path(datasets.cache_root)
    normalization = Path(datasets.normalization_path)
    checkpoint = source_checkpoint()
    for path, digest in (
        (checkpoint, CHECKPOINT_SHA256),
        (Path(datasets.manifest_path), datasets.expected_manifest_sha256),
        (normalization, datasets.expected_normalization_sha256),
        (Path(datasets.vocab_path), datasets.expected_vocab_sha256),
    ):
        if sha256_file(path) != digest:
            raise ValueError(f"Invalid source checkpoint or data hash: {path}")
    validate_speaker_cache_metadata(
        cache / "camp",
        model_id=datasets.speaker_embedding_model_id,
        checkpoint_sha256=datasets.speaker_embedding_checkpoint_sha256,
    )
    mean, std, _ = load_normalization(normalization)
    # The VoxDub metadata pins the EMA only. Use the original spec for the
    # decoder source and BigVGAN checks after matching the EMA, as in mmdit.py.
    spec = read_json_object(Path(data_root) / "CelebVDub_svae1000k_sample_seed666_fp32/state/latents/spec.json")
    vox_spec = read_json_object(cache / "state/latents/spec.json")
    if any(spec["checkpoint"][key] != vox_spec["checkpoint"][key] for key in ("ema_step", "ema_sha256")):
        raise ValueError("VoxDub latent cache and decoder EMA differ")
    workspace = next(p.parent for p in CONFIG_PATH.parents if p.name == "my_papers_code")
    decoder, _ = load_semantic_vae_decoder(
        repo=workspace / "papers_codes/Semantic-VAE",
        checkpoint_root=workspace / "Semantic-VAE/semantic_vae_1000k",
        cache_spec=spec,
        device=device,
    )
    # This BigVGAN checkpoint has a first-call CUDA numerical transient.
    # Prime it before the first scored candidate, including after a restart.
    if device.type == "cuda":
        with torch.no_grad():
            decoder(torch.zeros(1, LATENT_DIM, 64, device=device))
    model = build_model(CONFIG_PATH, checkpoint, 150000, device)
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
    return AWMSource(cache, device, model, decoder, mean, std, records)

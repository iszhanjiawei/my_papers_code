"""
ein notation:
b - batch
n - sequence
nt - text sequence
nv - video sequence
nw - raw wave length
d - dimension
"""

from __future__ import annotations

import math
from random import random

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint

from aligndit.model.repa import masked_repa_cosine_loss
from f5_tts.model.cfm import CFM
from f5_tts.model.utils import (
    get_epss_timesteps,
    lens_to_mask,
    list_str_to_idx,
    list_str_to_tensor,
)


class CFM_VT(CFM):
    def __init__(
        self,
        *args,
        text_drop_prob=0.2,
        video_drop_prob=0.2,
        audio_video_ratio=4,
        ctc_lambda=0.1,
        repa_lambda=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # multimodal classifier-free guidance
        self.text_drop_prob = text_drop_prob
        self.video_drop_prob = video_drop_prob

        self.audio_video_ratio = audio_video_ratio  # audio to video ratio in length

        # ctc loss
        self.ctc_lambda = ctc_lambda
        if not math.isfinite(float(repa_lambda)) or float(repa_lambda) < 0.0:
            raise ValueError(f"repa_lambda must be finite and non-negative, got {repa_lambda}")
        self.repa_lambda = float(repa_lambda)

    def _tokens(self, text, device):
        if isinstance(text, list):
            if self.vocab_char_map is not None:
                text = list_str_to_idx(text, self.vocab_char_map)
            else:
                text = list_str_to_tensor(text)
        return text.to(device=device)

    @staticmethod
    def _lengths(lengths, batch, width, device, name, *, allow_empty=False):
        if lengths is None:
            lengths = torch.full((batch,), width, device=device, dtype=torch.long)
        else:
            lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
        if lengths.shape != (batch,) or not bool(((lengths >= int(not allow_empty)) & (lengths <= width)).all()):
            raise ValueError(f"Invalid {name} for batch {batch}, padded width {width}: {lengths}")
        return lengths

    def _paired_condition(self, reference, reference_lens, target_mask, text, text_lens, video, video_lens):
        """A ends immediately before B, even when different A lengths share a batch."""
        batch, target_width = target_mask.shape
        if reference.ndim != 3 or reference.shape[0] != batch or reference.shape[2] != self.num_channels:
            raise ValueError("reference must contain normalized [batch, A frames, latent channels]")
        if text.ndim != 2 or text.shape[0] != batch or video.ndim != 3 or video.shape[0] != batch:
            raise ValueError("Expected target text [batch,tokens] and video [batch,frames,channels]")
        device = target_mask.device
        width = reference.shape[1]
        reference_lens = self._lengths(reference_lens, batch, width, device, "reference lengths", allow_empty=True)
        idx = torch.arange(width, device=device)[None] - (width - reference_lens)[:, None]
        valid_ref = idx >= 0
        aligned = reference.gather(1, idx.clamp_min(0)[..., None].expand(-1, -1, self.num_channels))
        aligned = aligned.masked_fill(~valid_ref[..., None], 0)
        text_lens = self._lengths(text_lens, batch, text.shape[1], device, "target text lengths")
        video_lens = self._lengths(video_lens, batch, video.shape[1], device, "target video lengths")
        video_mask = lens_to_mask(video_lens, length=video.shape[1])
        text_mask = lens_to_mask(text_lens, length=text.shape[1])
        kwargs = dict(
            cond=F.pad(aligned, (0, 0, 0, target_width)),
            text=text.masked_fill(~text_mask, -1),
            video=video.masked_fill(~video_mask[..., None], 0),
            mask=torch.cat((valid_ref, target_mask), dim=1),
            text_mask=text_mask, video_mask=video_mask,
            generation_mask=F.pad(target_mask, (width, 0), value=False),
            prefix_width=width,
        )
        return kwargs

    @torch.no_grad()
    def sample(
        self, cond, text, duration, video, speaker_embedding=None, *, lens=None,
        video_lens=None, steps=32, cfg_strength=1.0, sway_sampling_coef=None,
        seed=None, max_duration=4096, vocoder=None, use_epss=True, no_ref_audio=False,
        cfg_strength_v=1.0, ignore_modality=None,
    ):
        """Generate only B. cond/lens describe clean A; duration counts only B frames."""
        self.eval()
        if steps <= 0 or ignore_modality not in (None, "text", "video"):
            raise ValueError("Invalid solver steps or conditioning modality")
        device, dtype = self.device, next(self.parameters()).dtype
        if cond.ndim != 3:
            raise ValueError("cond must contain normalized reference latents")
        cond = cond.to(device=device, dtype=dtype)
        batch = cond.shape[0]
        target_lens = torch.as_tensor(duration, dtype=torch.long, device=device)
        if target_lens.ndim == 0:
            target_lens = target_lens.expand(batch)
        target_lens = self._lengths(target_lens, batch, max_duration, device, "target duration")
        target_mask = lens_to_mask(target_lens)
        if video_lens is None:
            video_lens = target_lens.div(self.audio_video_ratio, rounding_mode="floor")
        text = self._tokens(text, device)
        if no_ref_audio:
            cond = cond[:, :0]
            lens = None
        fixed = self._paired_condition(
            cond, lens, target_mask, text, (text != -1).sum(dim=1),
            video.to(device=device, dtype=dtype), video_lens,
        )
        guided = cfg_strength >= 1e-5 or cfg_strength_v >= 1e-5
        def fn(t, x):
            pred, _ = self.transformer(
                x=F.pad(x, (0, 0, fixed["prefix_width"], 0)), time=t, **fixed,
                drop_text=ignore_modality == "text", drop_video=ignore_modality == "video",
                drop_speaker=no_ref_audio, speaker_embedding=speaker_embedding,
                cfg_infer=guided, cache=True,
            )
            if guided:
                if ignore_modality is None:
                    full, tts, null = pred.chunk(3, dim=0)
                    pred = full + (full - tts) * cfg_strength_v + (tts - null) * cfg_strength
                else:
                    full, null = pred.chunk(2, dim=0)
                    strength = cfg_strength_v if ignore_modality == "text" else cfg_strength
                    pred = full + (full - null) * strength
            return pred.masked_fill(~target_mask[..., None], 0)

        noise = []
        for length in target_lens.tolist():
            generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
            noise.append(torch.randn(length, self.num_channels, device=device, dtype=dtype, generator=generator))
        y0 = pad_sequence(noise, padding_value=0, batch_first=True)
        if use_epss:
            time = get_epss_timesteps(steps, device=device, dtype=dtype)
        else:
            time = torch.linspace(0, 1, steps + 1, device=device, dtype=dtype)
        if sway_sampling_coef is not None:
            time = time + sway_sampling_coef * (torch.cos(torch.pi / 2 * time) - 1 + time)
        self.transformer.clear_cache()
        try:
            trajectory = odeint(fn, y0, time, **self.odeint_kwargs)
        finally:
            self.transformer.clear_cache()
        out = trajectory[-1]
        if vocoder is not None:
            out = vocoder(out.transpose(1, 2))
        return out, trajectory

    def forward(
        self, inp, text, video, speaker_embedding=None, *, reference, reference_lens,
        lens=None, text_lens=None, video_lens=None, repa_features=None, repa_feature_lens=None,
        noise_scheduler=None,
    ):
        """Flow matching on all valid target frames, with a separate clean reference."""
        if inp.ndim != 3 or inp.shape[-1] != self.num_channels:
            raise ValueError("inp must contain normalized target latents [batch, B frames, channels]")
        batch, seq_len = inp.shape[:2]
        lens = self._lengths(lens, batch, seq_len, inp.device, "target lengths")
        mask = lens_to_mask(lens, length=seq_len)
        text = self._tokens(text, inp.device)
        if text_lens is None:
            text_lens = (text != -1).sum(dim=1)
        if video_lens is None:
            video_lens = lens.div(self.audio_video_ratio, rounding_mode="floor")
        cond = self._paired_condition(
            reference.to(inp), reference_lens, mask, text, text_lens, video, video_lens,
        )
        x1 = inp.masked_fill(~mask[..., None], 0)
        x0 = torch.randn_like(x1)
        time = torch.rand((batch,), dtype=inp.dtype, device=inp.device)
        flow = x1 - x0
        state = torch.lerp(x0, x1, time[:, None, None]).masked_fill(~mask[..., None], 0)
        drop_audio_cond = random() < self.audio_drop_prob
        choice = random()
        drop_all = choice < self.cond_drop_prob
        drop_text = choice < self.cond_drop_prob + self.text_drop_prob
        drop_video = drop_all or (
            not drop_text and choice < self.cond_drop_prob + self.text_drop_prob + self.video_drop_prob
        )
        drop_audio_cond |= drop_all
        use_repa = self.repa_lambda > 0
        if use_repa and (repa_features is None or repa_feature_lens is None):
            raise ValueError("positive repa_lambda requires cached repa_features and repa_feature_lens")
        outputs = self.transformer(
            x=F.pad(state, (0, 0, cond["prefix_width"], 0)), time=time, **cond,
            speaker_embedding=speaker_embedding, drop_speaker=drop_audio_cond,
            drop_audio_cond=drop_audio_cond, drop_text=drop_text, drop_video=drop_video,
            return_repa=use_repa,
        )
        pred, intermediates_ctc = outputs[:2]
        loss = F.mse_loss(pred[mask], flow[mask])
        component_losses = {"diff_loss": loss.item()}
        if use_repa:
            repa_loss = masked_repa_cosine_loss(outputs[2], repa_features, repa_feature_lens, lens, mask)
            loss = loss + self.repa_lambda * repa_loss
            component_losses["repa_loss"] = repa_loss.item()

        # ctc loss
        if self.ctc_lambda > 0:
            if not intermediates_ctc:
                raise RuntimeError(
                    "ctc_lambda is positive but the transformer returned no CTC intermediates; "
                    "check layer_indices_ctc"
                )
            ctc_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
            for intermediate in intermediates_ctc.values():
                z_tilde = intermediate["z_tilde"]
                z_lens = intermediate["z_lens"]
                ctc_loss += F.ctc_loss(
                    z_tilde.transpose(1, 0).log_softmax(-1),  # Log probabilities (n b c)
                    text,  # Target sequences (b nt)
                    z_lens,  # Length of inputs
                    text_lens,  # Length of targets
                    blank=self.transformer.text_embed.text_embed.num_embeddings,  # Blank token index
                    reduction="mean",  # Reduction method ('none', 'mean', 'sum')
                    zero_infinity=True,  # Ignore loss if log(0) happens
                )
            ctc_loss /= len(intermediates_ctc)
            loss += ctc_loss * self.ctc_lambda
            component_losses["ctc_loss"] = ctc_loss.item()

        return loss, component_losses, reference, pred

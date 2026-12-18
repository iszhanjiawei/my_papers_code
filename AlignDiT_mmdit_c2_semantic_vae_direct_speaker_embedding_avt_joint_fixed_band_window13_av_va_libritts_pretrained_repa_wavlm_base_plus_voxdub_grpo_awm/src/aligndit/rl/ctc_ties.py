"""A bounded target-transcript preference for groups with no within-group WER signal."""

import hashlib
import itertools
import json
import math
import re
import unicodedata
from pathlib import Path

import torch
from torch.nn import functional as F


# Offline facebook/wav2vec2-base-960h, revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156.
FILES = {
    "model.safetensors": "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
    "config.json": "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3",
    "vocab.json": "19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64",
}
DEFAULT_WEIGHT = 0.15
DEFAULT_SCALE = 0.1
MIN_SPREAD = 0.01


def transcript(text):
    """Preserve apostrophes. Never delete unpronounced/ambiguous numbers, currency or unknown symbols."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    if not re.fullmatch(r"""[A-Za-z '.,!?"():;\s–-]+""", text):
        return None
    tokens = re.findall(r"[A-Z]+(?:'[A-Z]+)*", text.upper())
    return "|".join(tokens) or None


class FrozenCTC:
    def __init__(self, folder: Path, device):
        from transformers import Wav2Vec2ForCTC

        for name, expected in FILES.items():
            digest = hashlib.sha256()
            with (folder / name).open("rb") as f:
                for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Unexpected CTC file: {name}")
        self.vocab = json.loads((folder / "vocab.json").read_bytes())
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            model, info = Wav2Vec2ForCTC.from_pretrained(
                str(folder),
                local_files_only=True,
                use_safetensors=True,
                mask_time_prob=0.0,
                mask_feature_prob=0.0,
                output_loading_info=True,
            )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Unexpected CTC weights: {info}")
        self.model = model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def score(self, waves, text):
        chars = transcript(text)
        if not chars:
            return None
        tokens = [self.vocab[c] for c in chars]
        # Every waveform is the decoded target only, at its exact 16 kHz length.
        x = torch.stack(waves).to(device=self.device, dtype=torch.float32)
        if x.ndim != 2 or not torch.isfinite(x).all():
            raise ValueError("Expected finite, equal-length mono target waveforms")
        x = (x * 32768).round().clamp(-32768, 32767) / 32768
        var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
        if (var < 1e-9).any():
            return None
        x = (x - mean) / torch.sqrt(var + 1e-7)
        logits = self.model(x).logits.float()
        frames = logits.size(1)
        if len(tokens) + sum(a == b for a, b in itertools.pairwise(tokens)) > frames:
            return None
        logp = logits.log_softmax(-1).transpose(0, 1).contiguous()
        labels = torch.tensor([tokens] * len(waves), device=logp.device, dtype=torch.long)
        loss = F.ctc_loss(
            logp, labels, [frames] * len(waves), [len(tokens)] * len(waves), blank=self.vocab["<pad>"], reduction="none"
        )
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite CTC score")
        return (-loss / len(tokens)).tolist()


def score_ties(group, waves, target_text, scorer):
    candidates = group["candidates"]
    if len({(c["wer"]["edits"], c["wer"]["words"]) for c in candidates}) != 1:
        group["ctc_status"] = "different_wer"
        return
    if any(c["silent"] for c in candidates):
        group["ctc_status"] = "silent"
        return
    scores = scorer.score(waves, target_text)
    if scores is None:
        group["ctc_status"] = "unsupported"
        return
    for candidate, score in zip(candidates, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError("Nonfinite CTC score")
        candidate["ctc_logp_per_char"] = score
    group["ctc_status"] = "active" if max(scores) - min(scores) >= MIN_SPREAD else "low_spread"


def apply_ties(advantages, groups, weight=DEFAULT_WEIGHT, scale=DEFAULT_SCALE):
    """Add only after standardizing the four original rewards. Never divide a tiny CTC spread by itself."""
    if not 0 <= weight <= 1 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid CTC contribution")
    delta = torch.zeros_like(advantages)
    for i, g in enumerate(groups):
        if g.get("ctc_status") != "active":
            continue
        cs = g["candidates"]
        v = advantages.new_tensor([c["ctc_logp_per_char"] for c in cs])
        centered = v - v.mean()
        delta[i] = weight * centered / centered.abs().max().clamp_min(scale)
        for c, correction in zip(cs, delta[i].tolist(), strict=True):
            c["ctc_delta"] = correction
    final = advantages + delta
    ii, jj = torch.triu_indices(advantages.size(1), advantages.size(1), offset=1)
    changed = (advantages[:, ii] - advantages[:, jj]) * (final[:, ii] - final[:, jj]) < 0
    logs = {
        "ctc/adjusted_groups": int((delta.abs().amax(1) > 0).sum()),
        "ctc/low_spread_groups": sum(g.get("ctc_status") == "low_spread" for g in groups),
        "ctc/unsupported_groups": sum(g.get("ctc_status") == "unsupported" for g in groups),
        "ctc/advantage_rms": float(delta.square().mean().sqrt()),
        "ctc/rank_flip_fraction": float(changed.double().mean()),
        "ctc/final_active_groups": int((final.abs().amax(1) > 0).sum()),
    }
    return final, logs

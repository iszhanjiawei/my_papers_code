"""Check all twelve AVT blocks on CPU, including padding and packed CFG."""

from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from aligndit.model.backbone.dit_vt_mm import DiT_VT_MMDiT


def check_attention(call, expected):
    query, key, _ = call.args
    assert not call.kwargs["is_causal"] and call.kwargs["dropout_p"] == 0
    mask = call.kwargs["attn_mask"]
    if mask.dtype == torch.bool:
        mask = torch.zeros_like(mask, dtype=query.dtype).masked_fill(~mask, -torch.inf)
    allowed = expected[:, None].expand(*query.shape[:-1], key.size(-2))
    bias = mask.expand_as(allowed)
    assert (bias[allowed] == 0).all() and torch.isneginf(bias[~allowed]).all()

    # Replay the actual Q/K and mask with identity values to expose SDPA probabilities.
    eye = torch.eye(key.size(-2)).expand(*key.shape[:2], -1, -1)
    probabilities = F.scaled_dot_product_attention(query, key, eye, **call.kwargs)
    assert (probabilities[~allowed] == 0).all()
    assert (probabilities[allowed] > 0).all()
    torch.testing.assert_close(probabilities.sum(-1), torch.ones_like(query[..., 0]))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(666)
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "src/aligndit/config/finetune_voxdub_repa.yaml")
    arch = OmegaConf.to_container(cfg.model.arch)
    width = arch["temporal_band_window_frames"]
    assert arch["temporal_band_mode"] == "hard" and width in (5, 9, 13, 17)
    assert arch["n_mm_layers"] == arch["n_text_layers"] == 12 and arch["depth"] == 18
    arch.update(dim=32, heads=4, dim_head=8, text_dim=16, conv_layers=1, use_conformer=False,
                video_dim=16, repa_target_dim=24, repa_projector_dim=48)
    model = DiT_VT_MMDiT(**arch, text_num_embeds=16, mel_dim=64)
    frames = 23
    positions = torch.arange(frames)
    inside = (positions[:, None] - positions[None, :]).abs() <= width // 2
    valid = positions[None] < torch.tensor([frames, frames - 3])[:, None]
    text_mask = torch.arange(4)[None] < torch.tensor([4, 3])[:, None]
    generated = valid & (positions[None] >= 3)
    inputs = dict(
        x=torch.randn(2, frames, 64), cond=torch.randn(2, frames, 64), time=torch.tensor([0.2, 0.8]),
        text=torch.randint(0, 16, (2, 4)).masked_fill(~text_mask, -1), text_mask=text_mask,
        video=torch.randn(2, frames, 16), mask=valid, video_mask=valid,
        complementary_mask=valid & ~generated, generation_mask=generated,
        speaker_embedding=torch.randn(2, 192),
    )
    for training, branches in ((True, 1), (False, 1), (False, 2), (False, 3)):
        model.train(training)
        # The original training loop suppresses A/V padding masks and always masks text padding.
        av = torch.ones_like(valid) if training else valid
        keys = torch.cat((av, av, text_mask), dim=1).repeat(branches, 1)
        expected = keys[:, None, :].expand(-1, keys.size(1), -1).clone()
        expected[:, :frames, frames:2 * frames] &= inside
        expected[:, frames:2 * frames, :frames] &= inside.T
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            model(**inputs, return_repa=training, cfg_infer=branches > 1, drop_video=branches == 2)
        joint = [call for call in sdpa.call_args_list if call.args[1].size(-2) == keys.size(1)]
        # Split A/V/T queries share a single joint key axis.
        assert len(joint) == 12 * 3
        for index, call in enumerate(joint):
            check_attention(call, expected.split([frames, frames, 4], dim=1)[index % 3])
        print(f"PASS width={width} training={training} branches={branches} AVT blocks=12")


if __name__ == "__main__":
    main()

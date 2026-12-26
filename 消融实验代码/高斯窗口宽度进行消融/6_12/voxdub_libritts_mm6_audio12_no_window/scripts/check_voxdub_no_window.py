"""CPU regression test for joint AVT attention without an A/V temporal prior."""
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from aligndit.model.backbone.dit_vt_mm import DiT_VT_MMDiT
from aligndit.model.depth_allocation import MM_LAYERS
from aligndit.model.no_window_contract import validate_no_window_config


@torch.no_grad()
def main():
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "src/aligndit/config/finetune_voxdub_repa.yaml")
    validate_no_window_config(cfg)
    torch.manual_seed(666)
    arch = OmegaConf.to_container(cfg.model.arch)
    # Keep the stage boundaries and supervision taps, reduce widths for a CPU forward pass.
    arch.update(dim=32, heads=4, dim_head=8, text_dim=16, conv_layers=1, use_conformer=False,
                video_dim=16, repa_target_dim=24, repa_projector_dim=48)
    model = DiT_VT_MMDiT(**arch, text_num_embeds=16, mel_dim=64)
    assert model.temporal_band is None
    valid = torch.arange(12)[None] < torch.tensor([12, 10])[:, None]
    text_mask = torch.arange(4)[None] < torch.tensor([4, 3])[:, None]
    generated = valid & (torch.arange(12)[None] >= 3)
    inputs = dict(
        x=torch.randn(2, 12, 64), cond=torch.randn(2, 12, 64), time=torch.tensor([0.2, 0.8]),
        text=torch.randint(0, 16, (2, 4)).masked_fill(~text_mask, -1), text_mask=text_mask,
        video=torch.randn(2, 12, 16), mask=valid, video_mask=valid,
        complementary_mask=valid & ~generated, generation_mask=generated,
        speaker_embedding=torch.randn(2, 192),
    )
    for training in (True, False):
        model.train(training)
        # Match the original policy, which suppresses A/V padding masks only during training.
        av = torch.ones_like(valid) if training else valid
        keys = torch.cat((av, av, text_mask), dim=1)
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            model(**inputs, return_repa=training)
        joint = [call for call in sdpa.call_args_list if call.args[1].size(-2) == keys.size(1)]
        assert len(joint) == MM_LAYERS
        for call in joint:
            assert call.args[0].size(-2) == keys.size(1) and not call.kwargs["is_causal"]
            torch.testing.assert_close(call.kwargs["attn_mask"], keys[:, None, None, :])
        assert model.last_temporal_band_sigma_seconds is None
        print(f"training={training}: {len(joint)} global AVT calls, only boolean key masks")

    block = model.eval().transformer_blocks[0]
    streams = [torch.randn(2, n, arch["dim"]) for n in (12, 12, 4)]
    masks = dict(mask=valid, v_mask=valid, text_mask=text_mask)
    actual = block.joint_attn(*streams, **masks)
    reference = block.joint_attn(*streams, **masks, temporal_band_bias=torch.zeros(2, 12, 12))
    for result, expected in zip(actual, reference):
        torch.testing.assert_close(result, expected)
    print("Audio, video and text outputs match the zero-bias reference")


if __name__ == "__main__":
    main()

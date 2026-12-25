"""CPU regression for one AVT attention layer. Run with PYTHONPATH=src python scripts/check_no_vt.py."""

import itertools
import math
import unittest

import torch

from aligndit.model.backbone.dit_vt_mm import MMDiTBlock_AVT


def dense_attention(block, streams, masks, band, allow_vt):
    """Use one full [A,V,T] square matrix as a reference for the split attention calls."""
    layers = (block.attn, block.v_attn, block.t_attn)
    qkv = [block._qkv(layer, stream) for layer, stream in zip(layers, streams)]
    q, k, v = (torch.cat(parts, dim=2) for parts in zip(*qkv))
    logits = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    lengths = [x.size(1) for x in streams]
    na, nv, _ = lengths
    a, video, text = slice(0, na), slice(na, na + nv), slice(na + nv, None)
    if band is not None:
        logits[:, :, a, video] += band[:, None]
        logits[:, :, video, a] += band.transpose(1, 2)[:, None]
    if not allow_vt:
        logits[:, :, video, text] = -torch.inf
        logits[:, :, text, video] = -torch.inf
    valid = [m if m is not None else torch.ones(x.shape[:2], dtype=torch.bool) for x, m in zip(streams, masks)]
    logits = logits.masked_fill(~torch.cat(valid, dim=1)[:, None, None, :], -torch.inf)
    y = (logits.softmax(dim=-1) @ v).transpose(1, 2).flatten(2)
    outputs = []
    for z, layer, mask in zip(y.split(lengths, dim=1), layers, valid):
        z = layer.to_out[1](layer.to_out[0](z))
        outputs.append(z.masked_fill(~mask[:, :, None], 0))
    return tuple(outputs)


class NoVideoTextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(666)
        opts = {"dim": 32, "heads": 4, "dim_head": 8, "ff_mult": 2, "dropout": 0.0, "qk_norm": "rms_norm"}
        self.full = MMDiTBlock_AVT(**opts, video_text_interaction=True)
        self.ablated = MMDiTBlock_AVT(**opts, video_text_interaction=False)
        self.ablated.load_state_dict(self.full.state_dict(), strict=True)
        self.inputs = tuple(torch.randn(2, n, 32, requires_grad=True) for n in (9, 7, 5))
        self.padding = tuple(torch.arange(n)[None] < torch.tensor([n, n - 2])[:, None] for n in (9, 7, 5))
        delta = torch.arange(9)[:, None] - torch.arange(7)[None, :]
        self.band = (-0.5 * (delta / 6).square()).expand(2, -1, -1)

    def test_dense_reference_and_backward(self):
        # Training suppresses A/V padding while retaining text padding. Evaluation can mask all three.
        cases = ((None, None, None), (None, None, self.padding[2]), self.padding)
        for enabled, use_band, mask_index in itertools.product((False, True), (False, True), range(len(cases))):
            with self.subTest(video_text_interaction=enabled, gaussian=use_band, masks=mask_index):
                block = self.full if enabled else self.ablated
                block.train(mask_index == 1)
                band = self.band if use_band else None
                masks = cases[mask_index]
                actual = block.joint_attn(
                    *self.inputs, mask=masks[0], v_mask=masks[1], text_mask=masks[2], temporal_band_bias=band
                )
                expected = dense_attention(block, self.inputs, masks, band, enabled)
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                probes = tuple(torch.randn_like(out) for out in expected)
                grads = torch.autograd.grad(actual, self.inputs, probes)
                reference = torch.autograd.grad(expected, self.inputs, probes)
                torch.testing.assert_close(grads, reference, atol=2e-6, rtol=2e-5)

    def test_only_direct_video_text_edges_are_removed(self):
        # Later blocks can still relay information through audio. Check only one attention call here.
        for enabled, block in ((True, self.full), (False, self.ablated)):
            outputs = block.joint_attn(*self.inputs, temporal_band_bias=self.band)
            for i, output in enumerate(outputs):
                grads = torch.autograd.grad(output.square().sum(), self.inputs, retain_graph=True, allow_unused=True)
                for j, grad in enumerate(grads):
                    with self.subTest(video_text_interaction=enabled, query=i, source=j):
                        if grad is not None:
                            self.assertTrue(torch.isfinite(grad).all())
                        connected = grad is not None and grad.count_nonzero().item() > 0
                        self.assertEqual(connected, enabled or {i, j} != {1, 2})


if __name__ == "__main__":
    unittest.main(verbosity=2)

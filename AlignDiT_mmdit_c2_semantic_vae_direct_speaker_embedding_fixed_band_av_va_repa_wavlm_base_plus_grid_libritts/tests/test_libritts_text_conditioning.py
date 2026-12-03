"""Check that LibriTTS flow learning reaches the text and speaker paths used downstream."""

import unittest

import torch

from aligndit.model.cfm_text_audio import CFMTextAudio
from aligndit.script.misc.smoke_test_adaptive_temporal_band import (
    BASE_ARCH, DiT_VT_MMDiT, assert_nonzero_finite, make_inputs, warm_start,
)


class LibriTTSTextAudioTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)
        self.backbone = warm_start(DiT_VT_MMDiT(
            **{**BASE_ARCH, "text_mask_padding": True, "text_audio_only": True}
        ))
        inputs = make_inputs()
        self.inputs = {k: v for k, v in inputs.items() if k not in ("video", "video_mask", "complementary_mask")}
        self.inputs.update(video=None, compute_ctc=False)

    def test_transcript_and_speaker_both_condition_velocity(self):
        model = self.backbone.eval()
        with torch.inference_mode():
            reference, _ = model(**self.inputs)
            text = self.inputs["text"]
            other_text = torch.where(self.inputs["text_mask"], (text + 1) % BASE_ARCH["text_num_embeds"], text)
            changed = {**self.inputs, "text": other_text}
            conditioned, _ = model(**changed)
            self.assertGreater((reference - conditioned).abs().max().item(), 1e-6)
            torch.testing.assert_close(model(**self.inputs, drop_text=True)[0], model(**changed, drop_text=True)[0])
            other_speaker, _ = model(**{**self.inputs, "speaker_embedding": -self.inputs["speaker_embedding"]})
            self.assertGreater((reference - other_speaker).abs().max().item(), 1e-6)

    def test_flow_loss_trains_native_cross_attention_without_video(self):
        model = CFMTextAudio(
            transformer=self.backbone, num_channels=64, ctc_lambda=0.0,
            audio_drop_prob=0.0, cond_drop_prob=0.0, text_drop_prob=0.0,
        )
        inputs = self.inputs
        loss, _, _, _ = model(
            inputs["x"], inputs["text"], inputs["speaker_embedding"],
            lens=inputs["mask"].sum(-1), text_lens=inputs["text_mask"].sum(-1),
        )
        loss.backward()
        assert_nonzero_finite(self, self.backbone.text_embed.text_embed.weight.grad, "text embedding")
        assert_nonzero_finite(self, self.backbone.speaker_proj.weight.grad, "speaker conditioning")
        for block in self.backbone.transformer_blocks[:self.backbone.n_mm_layers]:
            assert_nonzero_finite(self, block.cross_attn.out_proj.weight.grad, "audio-to-text attention")
            self.assertTrue(all(not p.requires_grad for n, p in block.named_parameters() if n.startswith("v_")))
        for module in (self.backbone.video_embed, self.backbone.projectors_ctc):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in module.parameters()))

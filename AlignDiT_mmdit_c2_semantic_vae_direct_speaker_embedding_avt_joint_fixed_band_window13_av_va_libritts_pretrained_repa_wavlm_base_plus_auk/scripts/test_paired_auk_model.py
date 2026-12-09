"""CPU regression checks for the independent-reference, target-only CFM."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from aligndit.model.cfm_vt import CFM_VT
from test_celeb_repa_transfer import inputs, miniature


class PairedModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.batch = inputs()
        self.a = torch.randn(2, 17, 64)
        self.a_lens = torch.tensor([17, 5])
        self.b_lens = torch.tensor([12, 10])
        self.teacher = torch.randn(2, 15, 24, requires_grad=True)

    def model(self, checkpoint=False):
        return CFM_VT(transformer=miniature(checkpoint=checkpoint), num_channels=64,
                      audio_video_ratio=1, repa_lambda=.1, ctc_lambda=.03)

    def forward_args(self):
        b = self.batch
        return dict(inp=b["x"], text=b["text"], video=b["video"],
                    speaker_embedding=b["speaker_embedding"], reference=self.a,
                    reference_lens=self.a_lens, lens=self.b_lens, text_lens=torch.tensor([4, 3]),
                    video_lens=self.b_lens, repa_features=self.teacher,
                    repa_feature_lens=torch.tensor([15, 12]))

    def test_full_target_objective_and_gradient_checkpointing(self):
        for checkpoint in (False, True):
            with self.subTest(checkpoint=checkpoint):
                model = self.model(checkpoint)
                with patch("aligndit.model.cfm_vt.random", return_value=.99):
                    with patch.object(model.transformer, "forward", wraps=model.transformer.forward) as call:
                        loss, items, _, pred = model(**self.forward_args())
                fields = call.call_args.kwargs
                width = self.a.shape[1]
                self.assertTrue(fields["x"][:, :width].eq(0).all())
                self.assertTrue(fields["cond"][:, width:].eq(0).all())
                torch.testing.assert_close(fields["cond"][1, width-5:width], self.a[1, :5])
                self.assertTrue(fields["generation_mask"][:, :width].eq(False).all())
                self.assertTrue(torch.equal(fields["generation_mask"][:, width:], self.batch["mask"]))
                self.assertTrue(torch.equal(model.transformer.last_temporal_band_valid_mask, self.batch["mask"]))
                self.assertEqual(pred.shape, self.batch["x"].shape)
                self.assertAlmostEqual(loss.item(), items["diff_loss"]+.03*items["ctc_loss"]+.1*items["repa_loss"], places=5)
                loss.backward()
                self.assertIsNone(self.teacher.grad)
                for parameter in (model.transformer.input_embed.proj.weight, model.transformer.repa_projector[0].weight):
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_cfg_target_duration_reference_and_padding(self):
        model = self.model()
        b = self.batch
        args = dict(cond=self.a, lens=self.a_lens, text=b["text"], duration=self.b_lens,
                    video=b["video"], speaker_embedding=b["speaker_embedding"], seed=11, steps=2)
        poisoned = F.pad(self.a, (0, 0, 0, 4), value=float("nan"))
        poisoned[1, 5:] = float("nan")
        video = b["video"].clone()
        video[1, 10:] = float("nan")
        for strength in (0., 1.):
            with self.subTest(cfg_strength=strength):
                cfg = dict(cfg_strength=strength, cfg_strength_v=strength)
                out, tr = model.sample(**args, **cfg)
                self.assertEqual(tr.shape, (3, 2, 12, 64))
                self.assertTrue(out[1, 10:].eq(0).all())
                other, _ = model.sample(**{**args, "cond": poisoned, "video": video}, **cfg)
                torch.testing.assert_close(other, out, atol=2e-6, rtol=2e-6)
                changed, _ = model.sample(**{**args, "cond": self.a+1}, **cfg)
                self.assertGreater((out-changed).abs().max().item(), 1e-5)

    def test_unconditional_dropout_removes_reference_and_speaker(self):
        model = self.model().eval()
        args = self.forward_args()
        with patch("aligndit.model.cfm_vt.random", return_value=0.), torch.no_grad():
            torch.manual_seed(1211)
            first = model(**args)[-1]
            torch.manual_seed(1211)
            second = model(**{**args, "reference": self.a + 10,
                              "speaker_embedding": -args["speaker_embedding"]})[-1]
        torch.testing.assert_close(first, second, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

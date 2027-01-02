"""Tests for the bounded auxiliary feedback and validation-only protocol."""

import unittest
from unittest.mock import Mock

import torch

from aligndit.rl.ctc_ties import apply_ties, score_ties, transcript
from aligndit.rl.experiment_data import formal_dev_pairs, relative_advantages
from aligndit.rl.train_awm import dev_metrics


def group(edits=(0, 0, 0, 0)):
    return {
        "candidates": [
            {
                "wer": {"edits": e, "words": 10},
                "silent": False,
                "reward": {"text": 1 - e / 10, "sync": 0.6, "spk": 0.7, "emo": 0.8},
            }
            for e in edits
        ]
    }


class CTCTests(unittest.TestCase):
    def test_transcript(self):
        self.assertEqual(transcript("We’re ready, yes-no!"), "WE'RE|READY|YES|NO")
        for bad in ["", "...", "costs $3", "room 42", "R&B", "café"]:
            self.assertIsNone(transcript(bad))

    def test_bounded_centered_same_nonzero_wer(self):
        original = torch.tensor([[-1.0, -1.0, 1.0, 1.0]], dtype=torch.float64)
        g = group([1] * 4)
        scorer = Mock()
        scorer.score.return_value = [-11.0, -2.0, -1.0, -0.1]
        score_ties(g, [], "test", scorer)
        new, log = apply_ties(original, [g])
        self.assertEqual(log["ctc/adjusted_groups"], 1)
        delta = new - original
        self.assertLessEqual(delta.abs().max(), 0.15000001)
        self.assertAlmostEqual(delta.sum().item(), 0)
        self.assertTrue((delta.diff() > 0).all())
        self.assertAlmostEqual(dev_metrics([g])["corpus_wer_pct"], 10)
        disabled, _ = apply_ties(original, [g], weight=0)
        torch.testing.assert_close(original, disabled)

    def test_no_change_when_edit_counts_differ_or_when_silent(self):
        scorer = Mock()
        for g in (group([0, 1, 0, 1]), group()):
            if g["candidates"][1]["wer"]["edits"] == 0:
                g["candidates"][0]["silent"] = True
            score_ties(g, [], "test", scorer)
            a = torch.randn(1, 4)
            b, stats = apply_ties(a, [g])
            self.assertEqual(stats["ctc/adjusted_groups"], 0)
            torch.testing.assert_close(a, b)
        scorer.score.assert_not_called()

    def test_flat_wer_full_batch_no_noise_amplification(self):
        scorer = Mock()
        scorer.score.side_effect = [[-1.0, -1.001, -1.0, -1.0], None, [-1.0, -1.02, -1.0, -1.02]]
        groups = [group() for _ in range(3)]
        for g in groups:
            score_ties(g, [], "test", scorer)
        a, _, _ = relative_advantages(torch.ones(3, 4, 4), [2.0, 1.0, 1.0, 1.0])
        b, stats = apply_ties(a, groups, weight=0.1, scale=0.1)
        self.assertEqual(stats["ctc/adjusted_groups"], 1)
        torch.testing.assert_close(b[:2], a[:2])
        torch.testing.assert_close(b[2], torch.tensor([0.01, -0.01, 0.01, -0.01], dtype=b.dtype))
        with self.assertRaises(ValueError):
            apply_ties(a, groups, scale=0)

    def test_short_dev_never_uses_self(self):
        pairs = [
            {"target_key": f"val/a/{k}", "reference_key": f"val/b/{k}", "seconds": 5.2, "target_text": "hello"}
            for k in range(4)
        ]
        dev = formal_dev_pairs(pairs, 4, 666, protocols=("s2",))
        self.assertEqual(len(dev), 4)
        self.assertTrue(all(p["protocol"] == "s2" and p["target_key"] != p["reference_key"] for p in dev))


if __name__ == "__main__":
    unittest.main()

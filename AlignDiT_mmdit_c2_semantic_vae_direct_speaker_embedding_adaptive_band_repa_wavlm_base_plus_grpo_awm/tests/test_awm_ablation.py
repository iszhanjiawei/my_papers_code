import unittest

import torch

from aligndit.rl.experiment_data import relative_advantages


class AWMNormalizationAblations(unittest.TestCase):
    def setUp(self):
        self.scores = torch.tensor([
            [[0, 0, 0, 8], [0, 1, 1, 8], [0, 2, 2, 8]],
            [[0, 4, 0, 9], [0, 6, 2, 9], [0, 8, 1, 9]],
            [[0, 3, 1, 0], [0, 3, 1, 0], [0, 3, 1, 0]],
        ], dtype=torch.float64)
        self.weights = [0, 1, 1, 0]

    def test_default_matches_legacy_batch_outputs(self):
        default = relative_advantages(self.scores, self.weights)
        explicit = relative_advantages(self.scores, self.weights, normalization="batch")
        for actual, named in zip(default[:2], explicit[:2]):
            torch.testing.assert_close(actual, named, atol=0, rtol=0)
        self.assertEqual(default[2], explicit[2])
        a, b = self.scores[:, :, 1], self.scores[:, :, 2]
        legacy_fused = a / a.std(unbiased=False) + b / b.std(unbiased=False)
        torch.testing.assert_close(default[1], legacy_fused)

    def test_raw_uses_unscaled_weighted_scores_before_condition_normalization(self):
        adv, fused, logs = relative_advantages(self.scores, [0, 2, 1, 0], normalization="raw")
        wanted = 2 * self.scores[:, :, 1] + self.scores[:, :, 2]
        torch.testing.assert_close(fused, wanted)
        expected = (wanted[:2] - wanted[:2].mean(1, keepdim=True)) / wanted[:2].std(1, False, True)
        torch.testing.assert_close(adv[:2], expected)
        torch.testing.assert_close(adv[2], torch.zeros_like(adv[2]))
        self.assertEqual(logs["active_groups"], 2)

    def test_group_fusion_uses_global_scale_across_all_conditions(self):
        adv, fused, logs = relative_advantages(self.scores, self.weights, normalization="group")
        # [0,1,2] -> [-q,0,q] and [0,2,1] -> [-q,q,0].
        q = (3 / 2) ** 0.5
        expected = q * torch.tensor([[-2, 0, 2], [-2, 1, 1], [0, 0, 0]], dtype=self.scores.dtype)
        torch.testing.assert_close(fused, expected)
        torch.testing.assert_close(adv, expected / expected.std(unbiased=False))
        self.assertNotEqual(adv[0].std().item(), adv[1].std().item())
        self.assertTrue(torch.any(adv < 0) and torch.any(adv > 0))
        self.assertEqual(logs["active_groups"], 2)

    def test_group_cancellation_and_floor_return_zero(self):
        x = torch.tensor([[[1, 4, 0, 0], [1 + 1e-9, 2, 2, 0], [1, 0, 4, 0]]], dtype=torch.float64)
        adv, _, logs = relative_advantages(x, [1, 1, 1, 0], normalization="group")
        torch.testing.assert_close(adv, torch.zeros_like(adv))
        self.assertEqual(logs["active_groups"], 0)
        self.assertEqual(logs["sync_spk/rank_conflict_fraction"], 1.0)
        for mode in ("batch", "raw", "group"):
            adv, _, logs = relative_advantages(torch.ones_like(x), self.weights, normalization=mode)
            torch.testing.assert_close(adv, torch.zeros_like(adv))
            self.assertEqual(logs["sync_spk/comparable_pairs"], 0)
            self.assertEqual(logs["sync_spk/rank_conflict_fraction"], 0.0)

    def test_ranking_conflicts_exclude_ties_and_cross_condition_pairs(self):
        for mode in ("batch", "raw", "group"):
            *_, logs = relative_advantages(self.scores, self.weights, normalization=mode)
            self.assertEqual(logs["sync_spk/comparable_pairs"], 6)
            self.assertAlmostEqual(logs["sync_spk/rank_conflict_fraction"], 1 / 6)
        with self.assertRaisesRegex(ValueError, "Unknown reward normalization"):
            relative_advantages(self.scores, self.weights, normalization="unknown")


if __name__ == "__main__":
    unittest.main()


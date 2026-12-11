import unittest

import torch

from aligndit.rl_grid_loca.objective import centered_corrections, group_advantages, threshold_loss
from aligndit.rl_grid_loca.timing import frame_labels
from aligndit.rl_grid_loca.train import LoCASampler


class GridLoCATest(unittest.TestCase):
    text = "place blue by m five please"
    wrong = "please blue by m five please"
    spans = [(2 + 8 * i, 10 + 8 * i) for i in range(6)]
    frames = 52

    def candidate(self, hypothesis, edits, real=None):
        return {
            "hypothesis": hypothesis, "edits": edits,
            "grid_word_times": [(start / 40, end / 40) for start, end in self.spans],
            "loca_real_hypothesis": self.text if real is None else real,
        }

    def test_four_tied_substitutions_penalize_first_word_and_reward_last_word(self):
        rows = [self.candidate(self.wrong, 1) for _ in range(4)]
        sentence, delta, _ = group_advantages(
            self.text, rows, self.spans, self.frames, local_weight=0.2
        )
        torch.testing.assert_close(sentence, torch.zeros_like(sentence))
        self.assertTrue((delta[:, 2:10] < 0).all())
        self.assertTrue((delta[:, 42:50] > 0).all())
        self.assertEqual(delta[:, :2].count_nonzero().item(), 0)
        self.assertEqual(delta[:, 50:].count_nonzero().item(), 0)
        torch.testing.assert_close(delta.sum(dim=1), torch.zeros(4), atol=1e-6, rtol=0)

    def test_uniform_unknown_and_measured_utterances_center_independently(self):
        labels = torch.tensor([[-1, 0, 1, 1], [-1, 1, 1, 1], [0, -1, 0, 0], [-1, -1, -1, -1]],
                              dtype=torch.int8)
        delta = centered_corrections(labels, 0.2)
        expected = torch.zeros(4, 4)
        expected[0] = torch.tensor([0, -2 / 15, 1 / 15, 1 / 15])
        torch.testing.assert_close(delta, expected)

    def test_real_asr_confusion_makes_spurious_substitution_unavailable(self):
        candidate = self.candidate(self.wrong, 1, real=self.wrong)
        labels = frame_labels(self.text, candidate, self.spans, self.frames)
        self.assertTrue((labels[2:10] == -1).all())
        self.assertTrue((labels[42:50] == 1).all())
        torch.testing.assert_close(centered_corrections(labels[None], 0.2), torch.zeros(1, self.frames))

    def test_missing_real_audio_and_insert_boundaries_abstain(self):
        missing = self.candidate(self.wrong, 1)
        del missing["loca_real_hypothesis"]
        labels = frame_labels(self.text, missing, self.spans, self.frames)
        self.assertTrue((labels == -1).all())
        # One wrong first word and an insertion between the third and fourth words.
        extra = self.candidate("please blue by at m five please", 2)
        labels = frame_labels(self.text, extra, self.spans, self.frames)
        self.assertTrue((labels[2:10] == 0).all())
        self.assertTrue((labels[18:34] == -1).all())
        self.assertTrue((labels[42:50] == 1).all())

    def test_signed_regression_stops_at_both_reference_bounds(self):
        reference = torch.tensor([[0.08, 1.0, 1.0, 1.0]] * 2, requires_grad=True)
        errors = torch.tensor([[0.02, 0.96, 1.16, 1.03], [0.06, 0.70, 1.05, 1.30]],
                              requires_grad=True)
        advantage = torch.tensor([1.0, 1.0, -1.0, -1.0], requires_grad=True)
        loss = threshold_loss(errors, reference, advantage, positive_budget=0.1,
                              negative_margin=0.12, relative_fraction=0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        torch.testing.assert_close(errors.grad, torch.tensor([[0, 1, 0, -1], [1, 0, -1, 0]]) / 8)
        self.assertIsNone(reference.grad)
        self.assertIsNone(advantage.grad)

    def test_replay_retains_only_ties_with_measured_local_signal(self):
        pairs = [
            dict(target_key=f"grid/s1/u{i}", target_text=self.text, speaker="s1", seconds=3,
                 reference_key=f"grid/s1/u{(i+1) % 48}", reference_text="lay green at a five now",
                 reference_seconds=3)
            for i in range(48)
        ]
        spans = {pair["target_key"]: self.spans for pair in pairs}
        online = LoCASampler(pairs, spans, 666)
        resumed = LoCASampler(pairs, spans, 666)
        groups = []
        for index, pair in enumerate(online.next_batch()):
            slot = index % 4
            # In each protocol: measured tied errors, unmeasurable tied errors, or all correct.
            candidates = [{"edits": int(slot < 2)} for _ in range(4)]
            groups.append(dict(pair, candidates=candidates,
                               local={"sentence_tied_local_active": int(slot == 0)}))
        online.observe(groups)
        resumed.replay(groups)
        expected = {groups[i]["protocol"]: {groups[i]["target_key"]: (1, 1)} for i in (0, 4)}
        self.assertEqual(online.hard, expected)
        self.assertEqual(resumed.hard, expected)
        self.assertEqual(online.next_batch(), resumed.next_batch())


if __name__ == "__main__":
    unittest.main()

import unittest

import torch

from aligndit.rl_grid_word_local.data import OnlineConditionSampler
from aligndit.rl_grid_word_local.objective import group_advantages


class WordLocalObjectiveTest(unittest.TestCase):
    text = "bin red at b zero now"
    frames = 48
    spans = [(i * 8, (i + 1) * 8) for i in range(6)]
    times = [(left / 40, right / 40) for left, right in spans]

    def score(self, rows, weight=0.5):
        return group_advantages(self.text, rows, self.spans, self.frames, local_weight=weight)

    def candidate(self, hypothesis, edits):
        return {"hypothesis": hypothesis, "edits": edits, "grid_word_times": self.times}

    def test_equal_sentence_edits_credit_the_correct_slot_only(self):
        first_wrong = self.candidate("pin red at b zero now", 1)
        second_wrong = self.candidate("bin read at b zero now", 1)
        sentence, frame, counts = self.score([first_wrong, second_wrong])
        self.assertTrue(torch.equal(sentence, torch.zeros(2)))
        self.assertEqual(counts["active_local_slots"], 2)
        self.assertTrue((frame[0, :8] < 0).all())
        self.assertTrue((frame[0, 8:16] > 0).all())
        torch.testing.assert_close(frame[1], -frame[0])
        self.assertEqual(frame[:, 16:].count_nonzero().item(), 0)
        _, control, _ = self.score([first_wrong, second_wrong], weight=0)
        self.assertEqual(control.count_nonzero().item(), 0)

    def test_bad_clock_or_missing_timing_retains_sentence_reward(self):
        good = self.candidate(self.text, 0)
        for observed in (None, [(start + 2, end + 2) for start, end in self.times]):
            with self.subTest(timing=observed):
                bad = dict(self.candidate("pin red at b zero now", 1), grid_word_times=observed)
                sentence, frame, counts = self.score([good, bad])
                self.assertGreater(sentence[0].item(), 0)
                self.assertLess(sentence[1].item(), 0)
                self.assertEqual(counts["active_local_windows"], 0)
                self.assertEqual(frame.count_nonzero().item(), 0)

    def test_insertion_deletion_and_identical_candidates(self):
        good = self.candidate(self.text, 0)
        for hypothesis, edits in (("bin red at b zero", 1), ("bin red at b zero now please", 1)):
            with self.subTest(hypothesis=hypothesis):
                sentence, frame, counts = self.score([good, self.candidate(hypothesis, edits)])
                self.assertLess(sentence[1].item(), 0)
                self.assertEqual(counts["reliable_windows"], 6)
                self.assertEqual(frame.count_nonzero().item(), 0)
        for candidate in (good, self.candidate("pin red at b zero now", 1)):
            sentence, frame, _ = self.score([candidate, candidate])
            self.assertEqual(sentence.count_nonzero().item(), 0)
            self.assertEqual(frame.count_nonzero().item(), 0)


class WordLocalSamplerTest(unittest.TestCase):
    def test_fresh_and_hard_utterances_replay_in_both_settings(self):
        pairs = [dict(target_key=f"grid/s1/u{i}", target_text="bin red at b zero now",
                      speaker="s1", seconds=3, reference_key=f"grid/s1/u{(i+1) % 48}",
                      reference_text="place green by f one soon", reference_seconds=3)
                 for i in range(48)]
        spans = {p["target_key"]: WordLocalObjectiveTest.spans for p in pairs}
        current = OnlineConditionSampler(pairs, spans, 666)
        restored = OnlineConditionSampler(pairs, spans, 666)
        first = current.next_batch()
        self.assertEqual([p["sampling_source"] for p in first], ["new"] * 8)
        self.assertEqual([p["protocol"] for p in first], ["s1"] * 4 + ["s2"] * 4)
        groups = [dict(p, candidates=[{"edits": 0}, {"edits": int(i in (1, 5))}])
                  for i, p in enumerate(first)]
        current.observe(groups)
        restored.replay(groups)
        second = current.next_batch()
        self.assertEqual(restored.next_batch(), second)
        hard = [p for p in second if p["sampling_source"] == "hard"]
        self.assertEqual([(p["target_key"], p["protocol"]) for p in hard],
                         [(first[i]["target_key"], first[i]["protocol"]) for i in (1, 5)])
        self.assertEqual(len({p["target_key"] for p in second}), 8)
        prior_keys = {p["target_key"] for p in first}
        self.assertTrue(all(p["target_key"] not in prior_keys for p in second if p["sampling_source"] == "new"))


if __name__ == "__main__":
    unittest.main()

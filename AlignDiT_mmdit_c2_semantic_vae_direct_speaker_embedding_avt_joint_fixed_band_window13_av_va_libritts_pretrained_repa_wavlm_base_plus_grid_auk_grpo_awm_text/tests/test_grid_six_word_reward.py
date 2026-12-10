"""Public GRID WER normalization, real-audio gates and independent word penalties."""
import unittest

from aligndit.rl_six.six_word_reward import apply_focus_reward
from aligndit.rl_six.six_word_worker import align_transcript


class SixWordRewardTests(unittest.TestCase):
    def test_independent_words_and_real_audio_gate(self):
        alignment = align_transcript("place green in a seven soon", "Play screen in A7 soon.")
        self.assertEqual(alignment["substitutions"], 2)
        for checked, b in [("place,green", 2), (["green"], 1), ([], 0)]:
            with self.subTest(checked=checked):
                result = apply_focus_reward(alignment, checked)
                self.assertEqual(result["focus_edits"], b)
                self.assertEqual(result["reward"], -2 - b / 3)
                self.assertNotIn("q", result)
        with self.assertRaises(ValueError):
            apply_focus_reward(alignment, ["white"])

    def test_insertions_and_deletions(self):
        target = "bin white in a seven soon"
        perfect = align_transcript(target, "Bin white in A7 soon.")
        self.assertEqual(apply_focus_reward(perfect, ["bin", "white"])["reward"], 0)
        extra = apply_focus_reward(align_transcript(target, "lay " + target), ["bin", "white"])
        self.assertEqual((extra["edits"], extra["focus_edits"], extra["reward"]), (1, 0, -1))
        omitted = apply_focus_reward(align_transcript(target, ""), ["white"])
        self.assertEqual((omitted["deletions"], omitted["focus_edits"]), (6, 1))


if __name__ == "__main__":
    unittest.main()

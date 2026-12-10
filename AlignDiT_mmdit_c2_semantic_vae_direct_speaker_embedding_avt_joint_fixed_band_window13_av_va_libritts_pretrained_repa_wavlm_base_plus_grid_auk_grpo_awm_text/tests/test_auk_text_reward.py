"""Regression checks for the frozen, text-only GRID reward."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aligndit.rl.reward_worker import WhisperTextReward, mean_word_nll


class TextRewardTests(unittest.TestCase):
    def test_all_six_words_have_equal_weight(self):
        word_tokens = [[10, 11], [12], [13], [14], [15], [16]]
        probs = [0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.assertAlmostEqual(mean_word_nll(probs, word_tokens), -math.log(0.25) / 6)
        with self.assertRaises(ValueError):
            mean_word_nll(probs[:-1], word_tokens)

    def test_official_normalization_and_unclipped_edit_penalty(self):
        scorer = WhisperTextReward.__new__(WhisperTextReward)
        scorer.whisper = Mock()
        scorer.target_nll = Mock(return_value=-math.log(0.5))
        target = "place blue in a seven soon"
        with patch("aligndit.rl.reward_worker.decode_audio", return_value=np.zeros(48000, dtype=np.float32)):
            for text, expected in [
                ("Place blue in A7 soon.", (0, 0, 0)),
                ("Please blue in A7 soon.", (1, 0, 0)),
                ("", (0, 6, 0)),
                ("place blue in A7 soon " + "more " * 7, (0, 0, 7)),
            ]:
                with self.subTest(text=text):
                    scorer.whisper.transcribe.return_value = ([SimpleNamespace(text=text)], None)
                    result = scorer.score("candidate.wav", target)
                    self.assertEqual((result["substitutions"], result["deletions"], result["insertions"]), expected)
                    self.assertEqual(result["words"], 6)
                    self.assertEqual(result["reward"], -sum(expected) + 0.125)
                    self.assertEqual(scorer.target_nll.call_args.args[1], target.split())
                    self.assertEqual(scorer.whisper.transcribe.call_args.kwargs, {"language": "en", "beam_size": 5})


if __name__ == "__main__":
    unittest.main()

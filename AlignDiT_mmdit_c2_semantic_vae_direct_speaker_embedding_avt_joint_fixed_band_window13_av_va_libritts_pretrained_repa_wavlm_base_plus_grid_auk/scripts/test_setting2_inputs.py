"""Regression checks for independent prompt acoustics and target-only generation."""
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from aligndit.script.eval.infer_setting2_dubbing import sample_target


class Setting2Inputs(unittest.TestCase):
    def test_prompt_and_target_lengths_are_independent(self):
        for p, t in ((3, 9), (9, 3)):
            reference = np.ones((p, 64), np.float32)
            video = np.ones((t, 1024), np.float32)
            speaker = np.ones(192, np.float32)
            target_text = "longer than the reference"
            model = Mock()
            expected = torch.full((1, t, 64), 0.75)
            model.sample.return_value = expected, None
            result = sample_target(model, reference, speaker, video, target_text,
                                   np.zeros(64), np.full(64, 2), "cpu", seed=5)
            self.assertIs(result, expected)
            kwargs = model.sample.call_args.kwargs
            self.assertEqual(kwargs["text"], [target_text])
            self.assertEqual(kwargs["lens"].item(), p)
            self.assertEqual(kwargs["duration"].item(), t)
            torch.testing.assert_close(kwargs["cond"][0], torch.from_numpy(reference / 2))
            torch.testing.assert_close(kwargs["video"][0], torch.from_numpy(video))
            torch.testing.assert_close(kwargs["speaker_embedding"][0], torch.from_numpy(speaker))

    def test_sampler_must_generate_exactly_target_frames(self):
        model = Mock()
        model.sample.return_value = torch.ones((1, 12, 64)), None
        with self.assertRaisesRegex(ValueError, "target latent"):
            sample_target(model, np.ones((9, 64), np.float32), np.ones(192, np.float32),
                          np.ones((3, 1024), np.float32), "target", np.zeros(64),
                          np.ones(64), "cpu", seed=5)


if __name__ == "__main__":
    unittest.main()

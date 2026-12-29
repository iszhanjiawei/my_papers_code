"""Check the optional short-reference policy without opening the test sets."""

import itertools
import unittest
from collections import Counter

from aligndit.rl.cross_speaker import validate_cross_pair
from aligndit.rl.dual_v4 import batches


class DualTests(unittest.TestCase):
    def test_short_only(self):
        target = dict(
            split="train",
            utterance_key="train/A/t",
            video_id="A",
            text="some fresh text",
            num_samples=96000,
            latent_frames=240,
            mouth_frames=150,
        )
        reference = dict(
            split="train",
            utterance_key="train/B/r",
            video_id="B",
            text="old sentence",
            num_samples=32000,
            latent_frames=80,
            mouth_frames=50,
            parent_key="train/B/source",
            head_ms=100,
            tail_ms=100,
        )
        pair = dict(
            target_key=target["utterance_key"],
            reference_key=reference["utterance_key"],
            ref_regime="short",
            cosine=0.14,
            wavlm_cosine=0.14,
        )
        validate_cross_pair(target, reference, pair)
        for field in ("num_samples", "latent_frames", "mouth_frames"):
            with self.assertRaises(ValueError):
                validate_cross_pair({**target, field: target[field] - 1}, reference, pair)
        for invalid in (
            {"head_ms": 90},
            {"tail_ms": 90},
            {"parent_key": None},
            {"num_samples": 25599},
            {"split": "test"},
        ):
            with self.assertRaises(ValueError):
                validate_cross_pair(target, {**reference, **invalid}, pair)
        with self.assertRaises(ValueError):
            validate_cross_pair(target, {**reference, "num_samples": 31999}, {**pair, "ref_regime": "standard"})

    def test_balance(self):
        rows = [dict(target_key=tag + str(i), ref_regime=tag) for tag in ("short", "standard") for i in range(40)]
        first = list(itertools.islice(batches(rows, 8, 666), 10))
        self.assertEqual(first, list(itertools.islice(batches(rows[::-1], 8, 666), 10)))
        self.assertEqual(len({p["target_key"] for batch in first for p in batch}), 80)
        for batch in first:
            self.assertEqual(Counter(p["ref_regime"] for p in batch), {"short": 4, "standard": 4})
            self.assertTrue(all(p["protocol"] == "s2" for p in batch))


if __name__ == "__main__":
    unittest.main()

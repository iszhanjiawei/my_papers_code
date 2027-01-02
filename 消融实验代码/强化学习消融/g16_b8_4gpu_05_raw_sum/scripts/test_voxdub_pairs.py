"""CPU tests for VoxDub cross-utterance pairing and formal AWM sampling."""

import itertools
import unittest

import numpy as np

from aligndit.rl.experiment_data import (
    _pair_video,
    _words,
    formal_dev_pairs,
    formal_training_batches,
    overlapping_text,
    reference_priority,
)


def clip(key, start, text, seconds=3):
    return {
        "utterance_key": f"train/v/{key}",
        "text": text,
        "start": start,
        "end": start + seconds,
        "num_samples": seconds * 16000,
    }


class PairTests(unittest.TestCase):
    def test_text_overlap(self):
        self.assertTrue(overlapping_text(_words("It's A FINE day!"), _words("its a fine day tomorrow")))
        self.assertTrue(overlapping_text(_words("you know the way home"), _words("you know the way out")))
        self.assertFalse(overlapping_text(_words("old friends"), _words("make new friends")))

    def test_reference_selection(self):
        target = clip("a", 0, "target words")
        alternatives = [
            clip("b", 2, "overlaps in time"),
            clip("c", 3, "repeats target words"),
            clip("d", 6, "too short", 1),
            clip("e", 7, "too long", 11),
            clip("f", 18, "same vector"),
            clip("g", 21, "different speaker"),
        ]
        rows = [target, *alternatives]
        vectors = [[1, 0]] + [[0.8, 0.6]] * 4 + [[1, 0], [0.6, 0.8]]
        self.assertFalse(any(p["target_key"] == "train/v/a" for p in _pair_video(rows, vectors)))
        rows.extend([clip("h", 24, "allowed first", 2), clip("i", 26, "allowed second", 10)])
        vectors.extend([[0.8, 0.6], [0.9, 0.4]])
        expected = min(("train/v/h", "train/v/i"), key=lambda ref: reference_priority("train/v/a", ref))
        for ordered, embeddings in ((rows, vectors), (rows[::-1], vectors[::-1])):
            pair = next(p for p in _pair_video(ordered, embeddings) if p["target_key"] == "train/v/a")
            self.assertEqual(pair["reference_key"], expected)
            self.assertTrue(np.isfinite(pair["cosine"]))

    def test_protocol_schedule_and_dev(self):
        pairs = [
            {
                "target_key": f"val/v{i % 4}/{i}",
                "reference_key": f"val/v{i % 4}/ref",
                "target_text": "example",
                "reference_text": "another text",
                "seconds": 3.0,
            }
            for i in range(21)
        ]
        batches = list(itertools.islice(formal_training_batches(pairs, 8, 4, 666), 6))
        self.assertEqual(batches[3:], list(itertools.islice(formal_training_batches(pairs, 8, 4, 666), 3, 6)))
        for batch in batches:
            self.assertEqual(len({p["target_key"] for p in batch}), 8)
            self.assertEqual(sum(p["target_key"] == p["reference_key"] for p in batch), 4)
        dev = formal_dev_pairs(pairs, 4, 666)
        self.assertEqual(dev, formal_dev_pairs(pairs[::-1], 4, 666))
        self.assertEqual(len({p["target_key"].split("/")[1] for p in dev}), 4)
        for same, cross in zip(dev[::2], dev[1::2]):
            self.assertEqual(same["target_key"], cross["target_key"])
            self.assertEqual(same["reference_key"], same["target_key"])
            self.assertNotEqual(cross["reference_key"], cross["target_key"])


if __name__ == "__main__":
    unittest.main()

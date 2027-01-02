"""CPU checks for Cross Speaker Short eligibility and assignment."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from aligndit.rl import cross_speaker as cs


def clip(video, seconds, text, split="train"):
    row = {key: hz * seconds for key, hz in cs.CLOCKS}
    row.update(utterance_key=f"{split}/{video}/S0", split=split, video_id=video, text=text)
    return row


class CrossSpeakerTests(unittest.TestCase):
    def setUp(self):
        self.t = clip("t", 7, "long target utterance")
        self.r = clip("r", 3, "reference speech")
        self.p = {
            "target_key": self.t["utterance_key"],
            "reference_key": self.r["utterance_key"],
            "cosine": 0.15,
            "wavlm_cosine": 0.15,
            "protocol": "s2",
        }

    def test_duration_boundary_on_every_clock(self):
        # 3 / (3 + 7) == 30%, and 3 + 9 == 12 seconds.
        cs.validate_cross_pair(self.t, self.r, self.p)
        cs.validate_cross_pair(clip("t", 9, self.t["text"]), self.r, self.p)
        for key, hz in cs.CLOCKS:
            for ticks in (7 * hz - 1, 9 * hz + 1):
                with self.subTest(key=key, ticks=ticks), self.assertRaises(ValueError):
                    cs.validate_cross_pair({**self.t, key: ticks}, self.r, self.p)
            for ticks in (2 * hz - 1, 3 * hz + 1):
                with self.subTest(key=key, ticks=ticks), self.assertRaises(ValueError):
                    cs.validate_cross_pair(self.t, {**self.r, key: ticks}, self.p)

    def test_no_same_source_split_leakage_or_repeated_text(self):
        for delta in ({"video_id": "t"}, {"split": "test"}, {"split": "val"}, {"text": "target utterance"}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                cs.validate_cross_pair(self.t, {**self.r, **delta}, self.p)
        with self.assertRaises(ValueError):
            cs.validate_cross_pair({**self.t, "split": "test"}, {**self.r, "split": "test"}, self.p)
        for delta in (
            {"protocol": "s1"},
            {"cosine": 0.1501},
            {"wavlm_cosine": 0.1501},
            {"cosine": float("nan")},
            {"reference_key": "train/wrong/S0"},
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                cs.validate_cross_pair(self.t, self.r, {**self.p, **delta})

    def test_assignment_checks_both_speaker_models(self):
        refs = [self.r, clip("a", 2, "another sample"), clip("b", 2, "a different example")]
        # First reference fails CAM++, second fails WavLM.
        cam = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
        wav = cam[[0, 2, 1, 3]]
        self.assertEqual(cs._match([self.t], refs, cam, wav, "train")[0]["reference_key"], "train/b/S0")
        with self.assertRaises(ValueError):
            cs._match([self.t], refs[:2], cam[:3], wav[:3], "train")

    def test_reference_budget(self):
        for split, n in (("train", 2), ("val", 4)):
            t = [clip(f"t{i}", 7, "any words", split) for i in range(n)]
            r = [clip(f"r{j}", 2, "different text", split) for j in range(2)]
            vectors = np.eye(n + 2)
            pairs = cs._match(t, r, vectors, vectors, split)
            self.assertEqual(pairs, cs._match(t, r, vectors, vectors, split))
            self.assertEqual(list(Counter(p["reference_key"] for p in pairs).values()), [n // 2, n // 2])
            for i, p in enumerate(pairs):
                cs.validate_cross_pair(t[i], next(row for row in r if row["utterance_key"] == p["reference_key"]), p)

    def test_split_and_duration_stratification(self):
        rows = [
            clip(f"{split}{i}", i, "sample words", split)
            for i in (2, 5, 6, 7, 9, 10)
            for split in ("train", "val", "test")
        ]
        records = {r["utterance_key"]: r for r in rows}
        with patch.object(cs, "TRAIN_PER_BIN", 1):
            targets, refs = cs._pool(records, "train")
            self.assertEqual([r["num_samples"] // 16000 for r in targets], [5, 6, 7, 9])
            self.assertEqual(len(refs), 1)
            self.assertTrue(all(r["split"] == "train" for r in targets + refs))


if __name__ == "__main__":
    unittest.main()

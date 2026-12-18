"""Regression checks for the train-only B cache and screened hard-pair quotas."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_hard_pairs import encode, load_mined, select_repeats

from aligndit.rl import cross_speaker as cs


class HardPoolTests(unittest.TestCase):
    def test_natural_repeat(self):
        for text in ("i i know", "do it do it now", "a b c d e a b c d e"):
            self.assertTrue(cs.adjacent_repeat({"text_norm": text}))
        self.assertFalse(cs.adjacent_repeat({"text_norm": "i know that i can"}))

    def test_gt_clean_bigram_before_one_edit_adjacent(self):
        records = {
            name: {"text_norm": text, "num_samples": 96000, "video_id": name}
            for name, text in (("a", "a a"), ("b", "a b c a b"), ("c", "x x"))
        }
        self.assertTrue(cs.repeated_bigram(records["b"]))
        self.assertFalse(cs.adjacent_repeat(records["b"]))
        pairs = [
            {"target_key": "a"},
            {"target_key": "b", "selection": "repeat_bigram"},
            {"target_key": "c"},
        ]
        gt = {k: {"edits": int(k == "a"), "words": 10} for k in records}
        selected = select_repeats(records, pairs, gt, 2)
        self.assertEqual([p["target_key"] for p in selected], ["c", "b"])
        self.assertEqual([p["selection"] for p in selected], ["repeat", "repeat_bigram"])

    def test_no_gt_ambiguity_or_duplicate_train_target(self):
        records = {
            f"k{i}": {
                "num_samples": i * 16000,
                "split": "train",
                "video_id": str(i),
                "text_norm": "a a",
            }
            for i in range(5, 9)
        }
        pairs = [{"target_key": k, "selection": "repeat"} for k in records]
        gt = {k: {"edits": n, "words": 10} for k, n in zip(records, (1, 0, 2, 0), strict=True)}
        selected = select_repeats(records, pairs, gt, 3)
        self.assertEqual([gt[p["target_key"]]["edits"] for p in selected], [0, 0, 1])
        self.assertEqual(len(select_repeats(records, pairs, gt, 4)), 3)
        with patch.object(cs, "TRAIN_PER_BIN", 1):
            cs._check_hard_pool(pairs, records, {"repeat": 4})
            with self.assertRaises(ValueError):
                cs._check_hard_pool(pairs[:-1] + [pairs[0]], records, {"repeat": 4})
            records["k8"]["split"] = "val"
            with self.assertRaises(ValueError):
                cs._check_hard_pool(pairs, records, {"repeat": 4})

    def test_mining_must_finish_and_hold_reference_fixed(self):
        candidate = {"target_key": "a", "reference_key": "b", "cosine": 0.1, "wavlm_cosine": -0.1}
        row = dict(candidate, gt_edits=0, edits=[1, 1, 0, 0], words=12, tier="A")
        status = {"finished": True, "processed": 1, "pool": 1, "quota": 800, "selected": 1}
        with tempfile.TemporaryDirectory() as d:
            selected = Path(d) / "selected.jsonl"
            summary = Path(d) / "summary.json"
            (Path(d) / "scores.jsonl").write_bytes(encode([row]))
            selected.write_bytes(encode([row]))
            summary.write_bytes(encode([dict(status, finished=False)]))
            with self.assertRaises(ValueError):
                load_mined(selected, [candidate], {})
            summary.write_bytes(encode([status]))
            self.assertEqual(load_mined(selected, [candidate], {})[0][0]["selection"], "unstable")
            for delta in ({"reference_key": "c"}, {"gt_edits": 1}, {"edits": [1, 1, 1, 1]}):
                selected.write_bytes(encode([dict(row, **delta)]))
                with self.assertRaises(ValueError):
                    load_mined(selected, [candidate], {})


if __name__ == "__main__":
    unittest.main()

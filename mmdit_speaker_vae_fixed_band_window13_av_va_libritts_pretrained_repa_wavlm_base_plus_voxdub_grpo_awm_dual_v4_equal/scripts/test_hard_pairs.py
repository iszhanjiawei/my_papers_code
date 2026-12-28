"""Regression checks for the train-only B cache and screened hard-pair quotas."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_hard_pairs import assemble, encode, load_mined, select_repeats, supplement_repeats
from mine_unstable import rollout_seed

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
        with self.assertRaises(ValueError):
            select_repeats(records, pairs, gt, 4)
        with patch.object(cs, "TRAIN_PER_BIN", 1):
            cs._check_hard_pool(pairs, records, {"repeat": 4})
            with self.assertRaises(ValueError):
                cs._check_hard_pool(pairs[:-1] + [pairs[0]], records, {"repeat": 4})
            records["k8"]["split"] = "val"
            with self.assertRaises(ValueError):
                cs._check_hard_pool(pairs, records, {"repeat": 4})

    @patch("build_hard_pairs.QUOTA", 1)
    def test_mining_must_finish_and_hold_reference_fixed(self):
        candidate = {"target_key": "a", "reference_key": "b", "cosine": 0.1, "wavlm_cosine": -0.1}
        row = dict(candidate, seed=rollout_seed(candidate), gt_edits=0, edits=[1, 1, 0, 0], words=12, tier="A")
        status = {
            "finished": True,
            "processed": 1,
            "unique_processed": 1,
            "pool": 1,
            "quota": 1,
            "selected": 1,
            "shortfall": 0,
        }
        with tempfile.TemporaryDirectory() as d:
            selected = Path(d) / "selected.jsonl"
            summary = Path(d) / "summary.json"
            path = Path(d) / "scores.jsonl"
            path.write_bytes(encode([row]))
            selected.write_bytes(encode([row]))
            for delta in (
                {"finished": False},
                {"quota": 800},
                {"selected": 0},
                {"shortfall": 1},
                {"unique_processed": 0},
            ):
                summary.write_bytes(encode([dict(status, **delta)]))
                with self.assertRaises(ValueError):
                    load_mined(selected, [candidate])
            summary.write_bytes(encode([status]))
            self.assertEqual(load_mined(selected, [candidate])[0][0]["selection"], "unstable")
            for delta in (
                {"reference_key": "c"},
                {"gt_edits": 1},
                {"edits": [1, 1, 1, 1]},
                {"tier": "C", "edits": [1, 2, 1, 2]},
            ):
                bad = encode([dict(row, **delta)])
                path.write_bytes(bad)
                selected.write_bytes(bad)
                with self.assertRaises(ValueError):
                    load_mined(selected, [candidate])
            first = dict(row, tier="tie", edits=[0] * 4)
            retry = dict(row, attempt=1, seed=rollout_seed(candidate, 1))
            summary.write_bytes(encode([dict(status, processed=2)]))
            selected.write_bytes(encode([retry]))
            path.write_bytes(encode([first, retry]))
            self.assertEqual(load_mined(selected, [candidate])[2], {"a": retry})
            for bad in (
                row,
                dict(retry, seed=row["seed"]),
                dict(retry, words=9),
                dict(retry, attempt=2, seed=rollout_seed(candidate, 2)),
            ):
                path.write_bytes(encode([first, bad]))
                selected.write_bytes(encode([bad]))
                with self.assertRaises(ValueError):
                    load_mined(selected, [candidate])

    def test_repeated_phrases_exclude_accepted_targets_and_references(self):
        records = {k: {"text_norm": "a b c a b"} for k in "abcde"}
        scores = {
            k: {
                "target_key": k,
                "reference_key": "x" if k in "ab" else "y",
                "gt_edits": 0,
                "words": 10,
                "tier": "tie",
                "cosine": 0.0,
                "wavlm_cosine": 0.1,
            }
            for k in records
        }
        scores["c"]["tier"] = "outlier"
        extras, gt = supplement_repeats(records, [scores["a"]], scores)
        self.assertEqual([p["target_key"] for p in extras], ["d"])
        self.assertEqual(gt, {"d": {"edits": 0, "words": 10}})

    @patch.object(cs, "TRAIN_PER_BIN", 1)
    def test_control_shortfall_prefers_clean_unmined_target(self):
        records = {
            k: {"num_samples": t * 16000, "text_norm": "hello there", "video_id": k}
            for k, t in zip("abcde", (5, 6, 7, 8, 8), strict=True)
        }

        def pair(k, label):
            return {"target_key": k, "reference_key": k + "r", "cosine": 0.01, "wavlm_cosine": 0.03, "selection": label}

        train = [pair("c", "ordinary")]
        candidates = [pair("d", "ordinary"), pair("e", "ordinary")]
        pairs, repairs = assemble(
            records,
            train,
            [pair("a", "repeat")],
            [pair("b", "unstable")],
            ({}, None, None),
            candidates,
            {"d": {"tier": "gt_error"}, "e": {"tier": "tie"}},
        )
        self.assertEqual([p["target_key"] for p in pairs], ["a", "b", "c", "e"])
        self.assertEqual(repairs, 0)


if __name__ == "__main__":
    unittest.main()

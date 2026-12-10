"""Regression tests for AuK independent references and per-condition text advantages."""

import itertools
import unittest

import torch

from aligndit.rl.experiment_data import (
    _speaker_partitions, formal_dev_pairs, formal_training_batches, text_advantages,
)


class GridAukTextGroups(unittest.TestCase):
    def setUp(self):
        rows = {}
        for speaker in ("s1", "s2"):
            for i in range(8):
                key = f"grid/{speaker}/clip{i}"
                rows[key] = dict(target_key=key, target_text=f"command {i}", speaker=speaker, seconds=3.0)
        self.rows = rows

    def test_reference_split_and_setting_identity(self):
        train, dev = _speaker_partitions(self.rows)
        self.assertEqual((train, dev), _speaker_partitions(dict(reversed(list(self.rows.items())))))
        train_keys = {p["target_key"] for p in train}
        dev_keys = {p["target_key"] for p in dev}
        self.assertTrue(train_keys.isdisjoint(dev_keys))
        self.assertEqual(train_keys | dev_keys, self.rows.keys())
        for split in (train, dev):
            self.assertCountEqual((p["target_key"] for p in split), (p["reference_key"] for p in split))
            for pair in split:
                self.assertEqual(self.rows[pair["reference_key"]]["speaker"], pair["speaker"])
                self.assertNotEqual(pair["target_text"], pair["reference_text"])
        targets = formal_dev_pairs(dev, count=3, seed=44)
        for s1, s2 in zip(targets[::2], targets[1::2]):
            self.assertEqual((s1["protocol"], s2["protocol"]), ("s1", "s2"))
            self.assertEqual(s1["target_key"], s2["target_key"])
            self.assertEqual(s1["reference_key"], s1["target_key"])
            self.assertEqual(s1["reference_text"], s1["target_text"])
            self.assertNotEqual(s2["reference_key"], s2["target_key"])

    def test_ambiguous_same_speaker_source_text_rejected(self):
        for row in self.rows.values():
            row["target_text"] = "same command"
        with self.assertRaisesRegex(ValueError, "distinct same-speaker"):
            _speaker_partitions(self.rows)

    def test_batches_deterministic_across_epoch_boundary(self):
        train, _ = _speaker_partitions(self.rows)
        def sample():
            batches = formal_training_batches(train, batch_size=5, same_conditions=2, seed=45)
            return list(itertools.islice(batches, 4))
        batches = sample()
        self.assertEqual(batches, sample())
        for batch in batches:
            self.assertEqual(len({p["target_key"] for p in batch}), 5)
            self.assertEqual(sum(p["protocol"] == "s1" for p in batch), 2)
        keys = [row["target_key"] for batch in batches for row in batch]
        self.assertEqual(len(set(keys[:len(train)])), len(train))

    def test_text_advantages_floor_and_all_correct(self):
        values = [[-0.98, -0.97], [-6., -2.], [0.01, 0.24], [-1., -1.]]
        counts = [[1, 1], [6, 2], [0, 0], [1, 1]]
        expected = torch.tensor([[-0.01, 0.01], [-1., 1.], [0., 0.], [0., 0.]], dtype=torch.float64)
        torch.testing.assert_close(text_advantages(values, counts), expected)

    def test_invalid_groups_rejected(self):
        for scores, counts in [
            ([1, 2], [1, 2]),
            ([[0.]], [[0]]),
            ([[0., 0.]], [[0, -1]]),
            ([[0., float("inf")]], [[0, 0]]),
            ([[0., 0.]], [[0.0, 0.5]]),
        ]:
            with self.subTest(scores=scores, counts=counts), self.assertRaises(ValueError):
                text_advantages(scores, counts)

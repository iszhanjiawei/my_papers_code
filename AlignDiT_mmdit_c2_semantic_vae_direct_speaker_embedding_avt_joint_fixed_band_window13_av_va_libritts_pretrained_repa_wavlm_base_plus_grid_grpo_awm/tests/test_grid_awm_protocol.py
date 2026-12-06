"""CPU regressions for GRID's reinforcement-learning condition and candidate groups."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from aligndit.rl import experiment_data as data
from aligndit.rl.train_awm import generate, matrix


def toy_rows():
    rows = {}
    for speaker in ("s2", "s11", "s23"):
        for number in range(40):
            key = f"grid/{speaker}/clip{number:02d}"
            # The same command can occur under *different* speakers in GRID.
            rows[key] = {"target_key": key, "target_text": f"command {number}", "speaker": speaker, "seconds": 3.0}
    return rows


class GridAwmProtocolTests(unittest.TestCase):
    def test_dev_withdrawal_precedes_same_speaker_reference_assignment(self):
        rows = toy_rows()
        train, dev = data._speaker_partitions(rows)
        self.assertEqual(Counter(row["speaker"] for row in dev), {"s2": 2, "s11": 2, "s23": 2})
        self.assertEqual((train, dev), data._speaker_partitions(dict(reversed(list(rows.items())))))
        target_sets = []
        for pool in (train, dev):
            targets = [row["target_key"] for row in pool]
            references = [row["reference_key"] for row in pool]
            self.assertCountEqual(references, targets)
            self.assertEqual(len(set(targets)), len(targets))
            for pair in pool:
                target, reference = rows[pair["target_key"]], rows[pair["reference_key"]]
                self.assertEqual(target["speaker"], reference["speaker"])
                self.assertNotEqual(target["target_text"], reference["target_text"])
                self.assertEqual(pair["reference_text"], reference["target_text"])
            target_sets.append(set(targets))
        self.assertTrue(target_sets[0].isdisjoint(target_sets[1]))
        self.assertEqual(set.union(*target_sets), set(rows))

    def test_official_val_overlap_rejected_before_pairing(self):
        rows = toy_rows()
        duplicate = next(iter(rows))
        with TemporaryDirectory() as root:
            cache = Path(root) / data.GRID_CACHE_NAME
            cache.mkdir()
            (cache / "complete.json").write_text(json.dumps({
                "dataset": "GRID", "complete": True, "invalid": [], "missing": [],
                "split_counts": {"train": 29531, "val": 3274},
            }))
            with patch.object(data, "_grid_rows", side_effect=[rows, {duplicate: rows[duplicate]}]):
                with self.assertRaisesRegex(ValueError, "validation utterance"):
                    data.read_splits(Path(root))

    def test_eight_conditions_have_separate_four_candidate_advantages(self):
        train, _ = data._speaker_partitions(toy_rows())
        batch = next(data.formal_training_batches(train, batch_size=8, same_conditions=2, seed=666))
        self.assertEqual(Counter(p["protocol"] for p in batch), {"s1": 2, "s2": 6})
        for pair in batch:
            self.assertEqual(pair["target_key"] == pair["reference_key"], pair["protocol"] == "s1")

        source = Mock()
        scorer = Mock(last_wer_counts={"edits": 1, "words": 6})
        # Only the text reward varies within a group. Its baseline and its
        # direction of preference vary by condition to detect pooled advantages.
        source.rollout.side_effect = [(torch.tensor([i]), torch.ones(3)) for i in range(32)]
        scorer.score.side_effect = [
            {"text": 10 * b + (-1)**b * g, "sync": 0.25, "spk": 0.5, "emo": 0.75}
            for b in range(8) for g in range(4)
        ]
        groups = []
        for pair in batch:
            _, endpoints, group = generate(source, scorer, pair, 4, (666, "train", 1), 32, True)
            self.assertEqual(len(endpoints), 4)
            self.assertEqual(len({c["seed"] for c in group["candidates"]}), 4)
            groups.append(group)
        self.assertEqual(source.rollout.call_count, 32)
        self.assertEqual(scorer.score.call_count, 32)
        scores = torch.tensor(matrix(groups), dtype=torch.double)
        self.assertEqual(scores.shape, (8, 4, 4))
        advantages, _, diagnostics = data.relative_advantages(scores, [1, 1, 1, 1])
        expected = torch.tensor([-3, -1, 1, 3], dtype=torch.double) / (5 ** 0.5)
        for b in range(8):
            torch.testing.assert_close(advantages[b], (-1)**b * expected)
        self.assertEqual(diagnostics["active_groups"], 8)


if __name__ == "__main__":
    unittest.main()

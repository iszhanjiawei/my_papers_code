import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aligndit.rl.experiment_data import REWARDS, formal_dev_pairs, formal_training_batches, seed_for
from aligndit.rl.train_awm import evaluate_dev, main


class FormalScheduleTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            dict(target_key=f"celebvdub/train/v{i % 7}/{i}", reference_key=f"celebvdub/train/v{i % 7}/ref",
                 target_text="word " * (1 + i % 18), reference_text="another text", seconds=(i % 10) + 0.5)
            for i in range(43)
        ]

    def test_formal_cli_uses_text_weight_two_and_half_same_utterances(self):
        with tempfile.TemporaryDirectory() as tmp:
            for extra, same in (([], 4), (["--same-conditions", "0"], 0)):
                args = ["train_awm", "--formal", "--output", tmp, *extra]
                with patch("sys.argv", args), patch("aligndit.rl.train_awm.run") as run:
                    main()
                parsed = run.call_args.args[0]
                self.assertEqual(dict(zip(REWARDS, parsed.weights)), {"text": 2., "sync": 1., "spk": 1., "emo": 1.})
                self.assertEqual((parsed.batch_conditions, parsed.same_conditions, parsed.group), (8, same, 4))

    def test_formal_draws_are_reproducible_and_matched_across_arms(self):
        def batches(same):
            return formal_training_batches(self.pairs, 8, same, 666)

        observed = list(itertools.islice(batches(4), 12))
        targets = [[p["target_key"] for p in group] for group in observed]
        self.assertTrue(all(len(set(t)) == 8 for t in targets))
        flattened = list(itertools.chain.from_iterable(targets))
        for start in (0, 43):
            self.assertEqual(len(set(flattened[start:start+43])), 43)
        self.assertEqual(observed[9:], list(itertools.islice(batches(4), 9, 12)))
        for mixed, control in zip(observed, batches(0)):
            self.assertEqual([p["target_key"] for p in mixed], [p["target_key"] for p in control])
            self.assertEqual(sum(p["reference_key"] == p["target_key"] for p in mixed), 4)
            self.assertTrue(all(p["reference_key"] != p["target_key"] for p in control))

    def test_both_dev_protocols_use_identical_targets_and_noise(self):
        dev = formal_dev_pairs(self.pairs, 16, 666)
        self.assertEqual(dev, formal_dev_pairs(self.pairs[::-1], 16, 666))
        self.assertEqual(len({p["target_key"] for p in dev}), 16)
        self.assertTrue(any(p["seconds"] < 2 for p in dev))
        self.assertEqual(len({p["target_key"].split("/")[2] for p in dev}), 7)

        def generate(source, scorer, pair, count, seeds, nfe, keep_endpoints):
            protocol = pair["protocol"]
            edits = int(protocol == "s2")
            words = len(pair["target_text"].split())
            seed = seed_for(*seeds, pair["target_key"], 0)
            candidate = {"reward": dict.fromkeys(REWARDS, 1.), "seed": seed, "wer": {"edits": edits, "words": words}}
            return None, None, {**pair, "candidates": [candidate]}

        source = SimpleNamespace(model="online")
        with tempfile.TemporaryDirectory() as tmp, patch("aligndit.rl.train_awm.generate", generate):
            args = SimpleNamespace(seed=666, output=Path(tmp), nfe=32)
            evaluate_dev(args, source, None, dev, 250, None, "ema", sampling_seed=42)
            report = json.loads((args.output / "dev/step_000250.json").read_text())
        self.assertEqual(source.model, "online")
        self.assertEqual(report["sampling_seed"], 42)
        self.assertEqual(report["protocol_metrics"]["s1"]["corpus_wer_pct"], 0)
        for a, b in zip(report["records"][::2], report["records"][1::2]):
            self.assertEqual((a["protocol"], b["protocol"]), ("s1", "s2"))
            self.assertEqual(a["target_key"], a["reference_key"])
            self.assertEqual(a["target_key"], b["target_key"])
            self.assertNotEqual(b["target_key"], b["reference_key"])
            self.assertEqual(a["candidates"][0]["seed"], b["candidates"][0]["seed"])


if __name__ == "__main__":
    unittest.main()

"""Synthetic CPU checks for the dev-only EMA selector."""

import json
import tempfile
import unittest
from pathlib import Path

import select_cross_equal as app


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "dev").mkdir()
        (self.root / "checkpoints").mkdir()
        (self.root / "run_config.json").write_text(
            json.dumps(
                {
                    "seed": 42,
                    "base_update": 150000,
                    "base_checkpoint": "base.pt",
                    "dev_targets": 4,
                }
            )
        )
        self.write(0, 0, 0)

    def write(self, step, short, standard, regression=False):
        records = []
        for name, delta in (("short", short), ("standard", standard)):
            for i, words in enumerate((1, 9)):
                x = 0.2 + 0.2 * i
                candidate = {
                    "candidate": 0,
                    "seed": 11 + i,
                    "wer": {"edits": 1 - i, "words": words},
                    "reward": {"sync": x + delta, "emo": x, "spk": x - 0.01 if regression else x},
                }
                records.append(
                    {
                        "ref_regime": name,
                        "protocol": "s2",
                        "target_key": f"celebvdub/train/a/{i}",
                        "reference_key": f"celebvdub/train/b/{name}{i}",
                        "candidates": [candidate],
                    }
                )
        path = self.root / f"dev/step_{step:06d}.json"
        path.write_text(json.dumps({"rl_step": step, "sampling_seed": 42, "policy": "ema", "records": records}))
        if step:
            (self.root / f"checkpoints/model_{150000 + step}.pt").write_bytes(b"retained")
        return path

    def test_weighting_and_selection(self):
        self.write(250, 0.4, 0.4, regression=True)
        self.write(500, 0.4, 0.01)
        self.write(750, 0.1, 0.1)
        self.write(1000, 0.1, 0.1)
        out = app.select(self.root)
        self.assertEqual(out["baseline"]["regimes"]["short"]["corpus_wer_pct"], 10)
        self.assertEqual(out["baseline"]["population_sd"]["short"]["corpus_wer_pct"], 18)
        self.assertEqual(out["best"]["update"], 150750)
        self.assertAlmostEqual(out["best"]["worst_gain"], 0.25)

    def test_keep_baseline_without_two_positive_scores(self):
        self.write(250, 0.4, -0.01)
        out = app.select(self.root)
        self.assertIsNone(out["best"])
        self.assertEqual(out["candidate"]["rl_step"], 250)
        self.assertEqual(out["recommended_checkpoint"], "base.pt")

    def test_reject_changed_records_or_unavailable_weights(self):
        path = self.write(250, 0.2, 0.2)
        raw = path.read_text()
        for mutate in (
            lambda rows: rows.pop(),
            lambda rows: rows[0].update(reference_key="celebvdub/train/z/0"),
            lambda rows: rows[1]["candidates"][0].update(seed=999),
            lambda rows: rows[2]["candidates"][0]["wer"].update(words=4),
        ):
            obj = json.loads(raw)
            mutate(obj["records"])
            path.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                app.select(self.root)
        path.write_text(raw)
        (self.root / "checkpoints/model_150250.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            app.select(self.root)


if __name__ == "__main__":
    unittest.main()

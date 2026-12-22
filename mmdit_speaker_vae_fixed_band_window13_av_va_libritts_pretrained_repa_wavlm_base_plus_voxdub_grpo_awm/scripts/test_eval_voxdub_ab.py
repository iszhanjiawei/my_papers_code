"""CPU-only checks of validation-only EMA selection, independent of v4 data and model files."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eval_voxdub_v4 as app

from aligndit.rl.experiment_data import SEED, seed_for


class ValidationSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        pairs = {"val/a/0": ("val/b/1", 1), "val/b/0": ("val/a/1", 9)}
        for ctx in (patch.object(app, "RUNS", root), patch.object(app, "frozen_dev", return_value=pairs)):
            ctx.start()
            self.addCleanup(ctx.stop)
        targets = [{"target_key": k, "reference_key": r, "protocol": "s2"} for k, (r, _) in pairs.items()]
        for arm, counts in zip(app.AB_ARMS, ((2, 1, 1, 2), (3, 2, 1, 0)), strict=True):
            run = root / f"voxdub_150k_{arm}"
            (run / "dev").mkdir(parents=True)
            (run / "checkpoints").mkdir()
            (run / "dev_targets.json").write_text(json.dumps(targets))
            for step, edits in zip(app.DEV_STEPS, counts, strict=True):
                app.arm_checkpoint(arm, 150000 + step).write_bytes(b"retained")
                rows = []
                for i, row in enumerate(targets):
                    target = row["target_key"]
                    candidate = {
                        "candidate": 0,
                        "seed": seed_for(SEED, "dev", target, 0),
                        "wer": {"words": pairs[target][1], "edits": edits if i == 1 else 0},
                    }
                    rows.append({**row, "candidates": [candidate]})
                data = {
                    "rl_step": step,
                    "policy": "ema",
                    "sampling_seed": SEED,
                    "protocol_metrics": {"s2": {"corpus_wer_pct": 10 * edits}},
                    "records": rows,
                }
                self.path = run / "dev" / f"step_{step:06d}.json"
                self.path.write_text(json.dumps(data))

    def test_arm_selection_corpus_wer_and_earliest_tie(self):
        with patch.object(app, "get_rows", side_effect=AssertionError("Accessed test data")):
            picks = app.select_ema()
        self.assertEqual([picks[arm]["update"] for arm in app.AB_ARMS], [150500, 151000])
        self.assertEqual(picks[app.AB_ARMS[0]]["scores"][1]["corpus_wer_pct"], 10)

    def test_incomplete_repaired_or_misreported_dev_is_rejected(self):
        raw = self.path.read_bytes()
        for change in (
            lambda r: r["records"].pop(),
            lambda r: r["records"][0].update(reference_key="val/b/0"),
            lambda r: r["records"][0]["candidates"][0]["wer"].update(words=2),
            lambda r: r["protocol_metrics"]["s2"].update(corpus_wer_pct=3),
        ):
            data = json.loads(raw)
            change(data)
            self.path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                app.select_ema()

    def test_missing_snapshot_rejected_even_if_not_best(self):
        app.arm_checkpoint(app.AB_ARMS[0], 150250).unlink()
        with self.assertRaises(FileNotFoundError):
            app.select_ema()


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "scripts/evaluate_selected_awm.py"
spec = importlib.util.spec_from_file_location("awm_selection", path)
selection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selection)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "dev").mkdir()
        (self.root / "checkpoints").mkdir()
        self.report(0, 5, .55, .60, .72)

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, step, wer, sync, spk, emo, seed=42):
        report = {"policy": "ema", "rl_step": step, "reward_means": {
            "corpus_wer_pct": wer, "sync": sync, "spk": spk, "emo": emo},
            "records": [{"target_key": "target", "reference_key": "ref", "candidates": [{"seed": seed}]}]}
        (self.root / "dev" / f"step_{step:06d}.json").write_text(json.dumps(report))
        if step:
            (self.root / "checkpoints" / f"model_{150000+step}.pt").touch()

    def test_selects_best_eligible_speaker_without_rewarding_wer_regression(self):
        self.report(50, 4.8, .55, .63, .74)
        self.report(100, 5.2, .56, .70, .75)
        self.assertEqual(selection.select_checkpoint(self.root)["selected"]["step"], 50)

    def test_fallback_is_marked_exploratory_and_seed_mismatch_is_rejected(self):
        self.report(50, 5.1, .55, .65, .73)
        result = selection.select_checkpoint(self.root)
        self.assertIn("exploratory", result["reason"])
        self.report(100, 4.8, .55, .65, .73, seed=43)
        with self.assertRaisesRegex(ValueError, "seeds changed"):
            selection.select_checkpoint(self.root)

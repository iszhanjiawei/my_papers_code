"""CPU-only regression tests for the paired CrossDub evaluation."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import eval_cross_equal as ev


class CrossEqualTest(unittest.TestCase):
    def test_release_binding(self):
        _, prompts, _, rows = ev.release()
        self.assertEqual(len(rows), 1000)
        self.assertEqual([p["reference_id"] for p in prompts], [r["reference_id"] for r in rows])
        self.assertFalse(any("target_audio" in p for p in prompts))
        with patch.object(ev.cb, "SAMPLE_KWARGS", dict(ev.SAMPLER, seed=7)):
            with self.assertRaises(ValueError):
                ev.release()

    def test_frozen_selection(self):
        run = ev.RUN
        ckpt = run / "checkpoints/model_150250.pt"
        choice = {"best": None, "candidate": {"update": 150250, "checkpoint": str(ckpt)}}
        selector = SimpleNamespace(select=lambda _: choice)
        with patch.dict(sys.modules, {"select_cross_equal": selector}), patch.object(ev.cb, "sha", return_value="hash"):
            with patch.object(ev, "load", return_value=choice):
                weight, update, info = ev.decision(run)
                self.assertEqual((weight, update, info["exploratory"]), (ckpt, 150250, True))
            with patch.object(ev, "load", return_value=dict(choice, best=choice["candidate"])):
                with self.assertRaisesRegex(ValueError, "reproduce"):
                    ev.decision(run)
            choice["candidate"]["checkpoint"] = str(run / "other/model_150250.pt")
            with patch.object(ev, "load", return_value=choice):
                with self.assertRaisesRegex(ValueError, "selected weight"):
                    ev.decision(run)

    def test_corpus_wer_and_coverage(self):
        rows = [dict(id="a", target_text="one"), dict(id="b", target_text="two three four")]
        base = ev.PROJECT / "runs/grpo_awm/cache/runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp, patch.dict(ev.PAPER["wer"], reference_words=4):
            folder = Path(tmp)
            for metric in ev.METRICS:
                values = [dict(id=row["id"], **{metric: float(i == 0)}) for i, row in enumerate(rows)]
                if metric == "wer":
                    for value, row in zip(values, rows):
                        value.update(truth=row["target_text"], raw_truth=row["target_text"], hypo="two three four")
                    values[0]["hypo"] = "wrong"
                    scores = dict(value=0.25, word_errors=1, reference_words=4)
                else:
                    scores = dict(value=0.5)
                (folder / f"_{metric}_results.jsonl").write_text("\n".join(map(json.dumps, values)) + "\nSummary")
                ev.cb.save_json(folder / f"_{metric}_summary.json", dict(scores, samples=2))
            self.assertEqual(ev.summary(folder, rows)["wer"]["value"], 0.25)
            with self.assertRaisesRegex(ValueError, "complete test list"):
                ev.summary(folder, rows[::-1])
            rows[0]["target_text"] = "a different input"
            with self.assertRaisesRegex(ValueError, "reference text"):
                ev.summary(folder, rows)


if __name__ == "__main__":
    unittest.main()

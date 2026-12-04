import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aligndit.rl.experiment_data import seed_for
from aligndit.rl.train_awm import dev_metrics


script = Path(__file__).resolve().parents[1] / "scripts/formal_awm_evaluation.py"
spec = importlib.util.spec_from_file_location("formal_awm_evaluation", script)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class PairedEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            {"target_key": key, "reference_key": key if protocol == "s1" else key + "_ref", "protocol": protocol}
            for key in ("a", "b")
            for protocol in ("s1", "s2")
        ]

    def report(self, step, seed, *, s1=1, s2=1, spk=0.5):
        records = []
        for row in self.pairs:
            edits = s1 if row["protocol"] == "s1" else s2
            reward = {"text": 1.0 - edits / 10, "spk": spk, "sync": 0.5, "emo": 0.5}
            c = {
                "seed": seed_for(seed, "dev", row["target_key"], 0),
                "reward": reward,
                "wer": {"edits": edits, "words": 10},
            }
            records.append(dict(row, candidates=[c]))
        return {
            "rl_step": step,
            "policy": "ema",
            "sampling_seed": seed,
            "records": records,
            "protocol_metrics": {p: dev_metrics([g for g in records if g["protocol"] == p]) for p in ev.PROTOCOLS},
        }

    def test_final_selection_with_two_finalists_and_complementary_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            args = SimpleNamespace(mode="finalize", run=run, output=run / "result", skip_formal_test=True)
            ev.write_json(
                run / "run_config.json",
                {"data_root": tmp, "dev_conditions": 2, "seed": 666, "nfe": 32, "eval_every": 250, "steps": 750},
            )
            ev.write_json(run / "latest.json", {"rl_step": 750})
            (run / "checkpoints").mkdir()
            for step, w1, w2, spk in [(0, 2, 2, 0.5), (250, 1, 2, 0.6), (500, 1, 1, 0.6), (750, 0, 1, 0.1)]:
                ev.write_json(run / "dev" / f"step_{step:06d}.json", self.report(step, 666, s1=w1, s2=w2, spk=spk))
                if step:
                    ev.checkpoint(run, step).touch()

            def score(args, pairs, steps, seeds, reports):
                self.assertEqual(set(steps), {0, 250, 500})
                for step in steps:
                    for seed in seeds[1:]:
                        error = 0 if step == 250 else 3 if step == 500 else 2
                        reports[step, seed] = self.report(step, seed, s1=error, s2=error)

            with (
                patch("aligndit.rl.experiment_data.read_splits", return_value=([], [])),
                patch("aligndit.rl.experiment_data.formal_dev_pairs", return_value=self.pairs),
                patch.object(ev, "evaluate_grid", side_effect=score),
            ):
                ev.run(args)
            selected = ev.read_json(args.output / "selection.json")
            self.assertEqual(selected["selected"]["step"], 250)
            self.assertEqual(selected["baseline"]["s1"]["words"], 60)
            self.assertFalse(selected["exploratory"])

    def test_reject_changed_seed_or_alignment(self):
        r = self.report(0, 666)
        r["records"][-1]["candidates"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            ev.verify_groups(r["records"], self.pairs, 666)
        with self.assertRaises(ValueError):
            ev.verify_groups(self.report(0, 666)["records"][::-1], self.pairs, 666)


if __name__ == "__main__":
    unittest.main()

"""Check the two-card job dependency chain without creating real training processes."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_short_ab as runner


class RunnerTests(unittest.TestCase):
    def exercise(self, needs_mining):
        jobs = []

        def launch(name, cmd, **env):
            jobs.append((name, cmd, env))
            return SimpleNamespace(wait=lambda: 0, poll=lambda: None)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "pilot_hard_train_v1").mkdir()
            (d / "pilot_hard_train_v1/summary.json").write_text(
                json.dumps({k: {"n": 64} for k in ("ordinary", "repeat")})
            )
            (d / "repeat_gt.json").write_text(json.dumps([0] * 1359))
            (d / "summary.json").write_text(json.dumps({"finished": not needs_mining}))
            with patch.multiple(
                runner,
                RUNS=d,
                HARD=d,
                MINED=d,
                launch=launch,
                alive=lambda *args: False,
                verify_loss=lambda *args: None,
            ):
                runner.main()
        names = [j[0] for j in jobs]
        self.assertEqual("mine_unstable" in names, needs_mining)
        if needs_mining:
            self.assertLess(names.index("mine_unstable"), names.index("short_ab_build"))
        trains = [i for i, n in enumerate(names) if n.startswith("grpo_awm_voxdub")]
        self.assertEqual(len(trains), 2)
        self.assertLess(trains[0], names.index("short_ab_build"))
        self.assertLess(names.index("short_ab_build"), trains[1])
        self.assertLess(trains[1], names.index("short_ab_select"))
        self.assertEqual([jobs[i][-1]["CUDA_VISIBLE_DEVICES"] for i in trains], ["0,1", "1,0"])
        self.assertTrue(all("--keep-eval-weights" in jobs[i][1] for i in trains))
        self.assertEqual(names[-1], "short_ab_results")
        self.assertTrue(all(e["VOXDUB_AB_BEST"] == "1" for _, _, e in jobs[-4:]))

    def test_finished_miner(self):
        self.exercise(False)

    def test_resume_miner(self):
        self.exercise(True)


if __name__ == "__main__":
    unittest.main()

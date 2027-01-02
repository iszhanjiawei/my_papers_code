"""Check the two-card job dependency chain without creating real training processes."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import run_short_ab as runner


GOOD = {"finished": True, "quota": 1600, "selected": 1600, "shortfall": 0}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.jobs = []
        self.miner_out = GOOD
        self.live = set()
        self.miner_failures = []
        (self.d / "pilot_hard_train_v1").mkdir()
        (self.d / "pilot_hard_train_v1/summary.json").write_text(
            json.dumps({k: {"n": 64} for k in ("ordinary", "repeat")})
        )
        (self.d / runner.CACHE_NAME).mkdir()
        self.miner = self.d / "summary.json"
        self.miner.write_text(json.dumps(GOOD))
        self.built = self.d / runner.CACHE_NAME / "summary.json"
        (self.d / "repeat_gt.json").write_text(json.dumps([0] * 1359))
        self.built.write_text(
            json.dumps(
                {"hard_mining": {"counts": {"ordinary": 5600, "repeat": 370, "repeat_bigram": 430, "unstable": 1600}}}
            )
        )

        def launch(name, cmd, **env):
            self.jobs.append((name, cmd, env))
            if name == "mine_unstable":
                if self.miner_failures:
                    with (self.d / "mine_unstable.log").open("a") as f:
                        f.write(self.miner_failures.pop(0))
                    return SimpleNamespace(wait=lambda: 1)
                self.miner.write_text(json.dumps(self.miner_out))
            if name == "short_ab_memory":
                self.live.add(name)
            return SimpleNamespace(wait=lambda: 0, poll=lambda: None)

        context = patch.multiple(
            runner,
            RUNS=self.d,
            MINED=self.d,
            HARD=self.d,
            LOG=self.d,
            launch=launch,
            alive=lambda name, _arg: name in self.live,
            verify_loss=lambda *_: None,
        )
        context.start()
        self.addCleanup(context.stop)

    @property
    def names(self):
        return [j[0] for j in self.jobs]

    def test_finished_miner(self):
        runner.main()
        names = self.names
        self.assertNotIn("mine_unstable", names)
        self.assertEqual(names.count("short_ab_memory"), 1)
        trains = [i for i, n in enumerate(names) if n.startswith("grpo_awm_voxdub")]
        self.assertEqual(len(trains), 2)
        self.assertLess(trains[0], names.index("short_ab_build"))
        self.assertLess(names.index("short_ab_build"), trains[1])
        self.assertLess(trains[1], names.index("short_ab_select"))
        self.assertEqual([self.jobs[i][-1]["CUDA_VISIBLE_DEVICES"] for i in trains], ["0,1", "1,0"])
        self.assertTrue(all("--keep-eval-weights" in self.jobs[i][1] for i in trains))
        self.assertEqual(names[-1], "short_ab_results")
        self.assertTrue(all(e["VOXDUB_AB_BEST"] == "1" for _, _, e in self.jobs[-4:]))

    def test_resume_legacy_finished_miner(self):
        self.miner.write_text(json.dumps({"finished": True, "quota": 800, "selected": 800}))
        runner.main()
        self.assertLess(self.names.index("mine_unstable"), self.names.index("short_ab_build"))
        cmd = self.jobs[self.names.index("mine_unstable")][1]
        self.assertEqual(cmd[cmd.index("--quota") + 1], "1600")
        self.assertEqual(cmd[cmd.index("--workers") + 1], "2")
        self.assertEqual(self.jobs[self.names.index("mine_unstable")][-1]["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_dual_oom_fallback(self):
        for failures in (1, 2):
            self.jobs.clear()
            self.miner.unlink()
            self.miner_failures = ["CUDA out of memory\n"] * failures
            control = Mock()
            control.wait.return_value = 0
            runner.ensure_mining(control)
            self.assertEqual(control.wait.call_count, failures - 1)
            self.assertEqual([j[-1]["CUDA_VISIBLE_DEVICES"] for j in self.jobs], ["0,1"] + ["1"] * failures)
            for _, cmd, _ in self.jobs[1:]:
                self.assertEqual(cmd[cmd.index("--workers") + 1], "1")
                self.assertEqual(cmd[cmd.index("--quota") + 1], "1600")

    def test_wait_for_active_miner(self):
        self.miner.unlink()
        with (
            patch.object(runner, "alive", side_effect=[True, False]),
            patch.object(runner.time, "sleep", side_effect=lambda _: self.miner.write_text(json.dumps(GOOD))),
        ):
            runner.ensure_mining(Mock())
        self.assertEqual(self.jobs, [])

    def test_stale_oom_not_retried(self):
        self.miner.unlink()
        self.miner_failures = ["CUDA out of memory\n", "different failure\n"]
        with self.assertRaisesRegex(RuntimeError, "Mining failed"):
            runner.ensure_mining(Mock())
        self.assertEqual(len(self.jobs), 2)

    def test_no_shortfall_or_old_quota(self):
        self.miner.unlink()
        for invalid in (
            dict(GOOD, finished=False),
            dict(GOOD, selected=1571),
            dict(GOOD, quota=800),
            dict(GOOD, shortfall=2),
        ):
            self.miner_out = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(RuntimeError, "1600"):
                runner.main()
            self.assertNotIn("short_ab_build", self.names)

    def test_reject_partial_repeat_gt(self):
        (self.d / "repeat_gt.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Incomplete GT check"):
            runner.main()
        self.assertNotIn("short_ab_build", self.names)

    def test_reject_old_or_inconsistent_counts(self):
        for counts in (
            {"ordinary": 6400, "unstable": 800, "repeat": 800},
            {"ordinary": 6400, "unstable": 1600},
            {"ordinary": 5600, "unstable": 1600, "repeat": 799, "extra": 1},
            {"ordinary": 5600, "unstable": 1600, "repeat": 800, "extra": 1},
        ):
            self.built.write_text(json.dumps({"hard_mining": {"counts": counts}}))
            with self.subTest(counts=counts), self.assertRaisesRegex(RuntimeError, "1,600"):
                runner.main()
            self.assertNotIn("grpo_awm_voxdub_150k_" + runner.B, self.names)

    def test_single_repeat_label(self):
        for key in ("repeat", "repeat_bigram"):
            self.built.write_text(
                json.dumps({"hard_mining": {"counts": {"ordinary": 5600, "unstable": 1600, key: 800}}})
            )
            runner.main()
            self.assertEqual(self.names[-1], "short_ab_results")

    def test_reuse_live_control_and_monitor(self):
        self.live.add("short_ab_memory")
        (self.d / f"grpo_awm_voxdub_150k_{runner.A}.pid").write_text("2345")
        run = self.d / f"voxdub_150k_{runner.A}"
        with (
            patch.object(runner.AttachedA, "poll", return_value=None),
            patch.object(runner.AttachedA, "wait", return_value=0),
        ):
            runner.main(attach_a=2345)
            with self.assertRaises(ValueError):
                runner.main(attach_a=3456)
        self.assertNotIn("short_ab_memory", self.names)
        self.assertNotIn("grpo_awm_" + run.name, self.names)
        self.assertIn("grpo_awm_voxdub_150k_" + runner.B, self.names)
        self.assertIn("short_ab_results", self.names)

    def test_attached_requires_identity_and_completion(self):
        name = f"voxdub_150k_{runner.A}"
        run = self.d / name
        (self.d / f"grpo_awm_{name}.pid").write_text("2345")
        (run / "checkpoints").mkdir(parents=True)
        for s in (150250, 150500, 150750, 151000):
            (run / f"checkpoints/model_{s}.pt").write_bytes(b"saved")
        (run / "dev").mkdir()
        argv = b"python\0-m\0aligndit.rl.train_awm\0--output\0" + str(run).encode() + b"\0"
        original = Path.read_bytes

        def fake_read(path):
            return argv if path == Path("/proc/2345/cmdline") else original(path)

        with patch.object(Path, "read_bytes", fake_read):
            proc = runner.AttachedA(0)
            self.assertIsNone(proc.poll())
            argv = b"unrelated"
            with self.assertRaisesRegex(RuntimeError, "Wrong process"):
                proc.poll()
            argv = b""
            self.assertEqual(proc.wait(), 1)
            (self.d / f"grpo_awm_{name}.log").write_text("Completed VoxDub AWM at update 151000\n")
            with self.assertRaisesRegex(RuntimeError, "Could not attach"):
                runner.AttachedA(2345)
            (run / "dev/step_001000.json").write_text(json.dumps({"rl_step": 1000}))
            self.assertEqual(runner.AttachedA(2345).wait(), 0)


if __name__ == "__main__":
    unittest.main()

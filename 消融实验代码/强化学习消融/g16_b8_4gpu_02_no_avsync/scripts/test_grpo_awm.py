import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from aligndit.rl.experiment_data import formal_dev_pairs, relative_advantages
from aligndit.rl.train_awm import restore, save_checkpoint, train, trim_reward_cache, update_ema


class GroupRewardTests(unittest.TestCase):
    def test_trim_only_large_idle_cuda_cache(self):
        with (
            patch("torch.cuda.memory_reserved", return_value=2 * 1024**3) as reserved,
            patch("torch.cuda.memory_allocated", side_effect=[1024**3, 1024**3 - 1]),
            patch("torch.cuda.empty_cache") as trim,
        ):
            trim_reward_cache(torch.device("cpu"))
            reserved.assert_not_called()
            trim_reward_cache(torch.device("cuda:1"))
            trim.assert_not_called()
            trim_reward_cache(torch.device("cuda:1"))
            trim.assert_called_once_with()

    def test_batch_scales_then_group_relative_signed_advantage(self):
        x = torch.tensor(
            [[[0, 1, 2, 1], [1, 0.99, 2, 1], [2, 1.01, 2, 1]], [[3, 2, 2, 0], [3, 5, 2, 0], [3, 3, 2, 0]]],
            dtype=torch.float64,
        )
        adv, _, diag = relative_advantages(x, [2, 1, 1, 1])
        score = (
            2 * x[:, :, 0] / x[:, :, 0].std(unbiased=False)
            + x[:, :, 1] / x[:, :, 1].std(unbiased=False)
            + x[:, :, 3] / x[:, :, 3].std(unbiased=False)
        )
        expected = (score - score.mean(1, keepdim=True)) / score.std(1, keepdim=True, unbiased=False)
        torch.testing.assert_close(adv, expected)
        self.assertEqual(diag["active_groups"], 2)
        self.assertEqual(diag["text_tied_fraction"], 0.5)

    def test_flat_group_and_change_of_units(self):
        x = torch.tensor([[[1, 3, 4, 0], [1, 3, 4, 0]], [[1, 3, 4, 1], [0, 5, 4, 0]]], dtype=torch.float64)
        adv, _, diag = relative_advantages(x, [1, 1, 1, 1])
        torch.testing.assert_close(adv[0], torch.zeros_like(adv[0]))
        self.assertEqual(diag["active_groups"], 1)
        transformed = x * torch.tensor([10.0, 1.0, 2.0, 0.1]) + 4
        actual, _, _ = relative_advantages(transformed, [1, 1, 1, 1])
        torch.testing.assert_close(adv, actual)

    def test_g16_snapshot_reward(self):
        from aligndit.rl import reward_ablation as ab
        from aligndit.rl.experiment_data import REWARDS

        self.assertEqual(REWARDS, ("text", "sync", "spk", "emo"))
        self.assertEqual(ab.NAME, "no_avsync")
        x = torch.randn(8, 16, 4, generator=torch.Generator().manual_seed(666), dtype=torch.float64)
        x *= torch.tensor([1., .1, .02, .003])
        x[0] = x[0, 0].clone()  # A completely tied group has zero advantage.
        adv, fused, _ = relative_advantages(x, ab.WEIGHTS, normalization=ab.NORMALIZATION)
        keep = [j for j in range(4) if j != 1]
        active = x[:, :, keep]
        expected = (active / active.std(dim=(0, 1), unbiased=False)).sum(2)
        x[:, :, 1] = torch.arange(16) * 100.
        changed, _, _ = relative_advantages(x, ab.WEIGHTS, normalization=ab.NORMALIZATION)
        torch.testing.assert_close(changed, adv, rtol=0, atol=0)
        torch.testing.assert_close(fused, expected)
        signed = (expected - expected.mean(1, keepdim=True)) / expected.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
        signed[0] = 0
        torch.testing.assert_close(adv, signed)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.folder = self.output / "checkpoints"
        self.last = self.folder / "model_last.pt"
        self.model, self.ema = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        self.ema.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.05)
        # CPU Adam buffers can still map the checkpoint when the shared volume unlinks it.
        self.addCleanup(lambda: self.optimizer.state.clear())
        before = self.ema.weight.detach().clone()
        self.model(torch.ones(1, 2)).sum().backward()
        self.optimizer.step()
        update_ema(self.ema, self.model, 0.8)
        torch.testing.assert_close(self.ema.weight, before * 0.8 + self.model.weight * 0.2)

    def save(self, step, total_steps=1000):
        save_checkpoint(self.output, self.model, self.ema, self.optimizer, step, total_steps)

    def test_500_step_single_final_and_recovery(self):
        final = self.folder / "model_150500.pt"
        for step in (1, 25, 250, 475, 500):
            save_checkpoint(self.output, self.model, self.ema, self.optimizer, step, 500,
                            recovery=True, final_only=True)
            self.assertEqual(list(self.folder.glob("*.pt")), [final if step == 500 else self.last])
        self.assertEqual(restore(self.output, self.model, self.ema, self.optimizer, 500,
                                 mixed=True, final_only=True), 500)
        # Simulate interruption just before the last atomic rename.
        final.replace(self.last)
        self.assertEqual(restore(self.output, self.model, self.ema, self.optimizer, 500,
                                 mixed=True, final_only=True), 500)
        self.assertEqual(list(self.folder.glob("*.pt")), [final])

    def test_rolling_and_final(self):
        for step in range(1, 1001):
            self.save(step)
            paths = {p.name for p in self.folder.glob("*")}
            expected = {"model_last.pt"} if step >= 250 else set()
            if step == 1000:
                expected.add("model_151000.pt")
            self.assertEqual(paths, expected)
            if step in (250, 499, 500, 750, 999, 1000):
                ckpt = torch.load(self.last, weights_only=True)
                self.assertEqual(ckpt["update"], 150000 + step // 250 * 250)
                self.assertEqual(
                    set(ckpt),
                    {
                        "ema_model_state_dict",
                        "model_state_dict",
                        "optimizer_state_dict",
                        "scheduler_state_dict",
                        "update",
                    },
                )
        final = self.folder / "model_151000.pt"
        self.assertEqual(torch.load(final, weights_only=True)["update"], 151000)
        final.unlink()
        self.assertEqual(restore(self.output, self.model, self.ema, self.optimizer, 1000), 1000)
        self.assertTrue(final.exists())

    def test_resume_after_failed_write(self):
        self.save(250)
        with patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.save(500)
        self.assertEqual(list(self.folder.iterdir()), [self.last])
        model, ema = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=1)
        self.assertEqual(restore(self.output, model, ema, opt, 1000), 250)
        torch.testing.assert_close(model.weight, self.model.weight)
        torch.testing.assert_close(ema.weight, self.ema.weight)
        torch.testing.assert_close(
            opt.state[model.weight]["exp_avg"], self.optimizer.state[self.model.weight]["exp_avg"]
        )
        self.assertEqual(opt.param_groups[0]["lr"], 0.05)

    def test_nonmultiple_final(self):
        self.save(250, 251)
        self.save(251, 251)
        self.assertEqual(torch.load(self.last, weights_only=True)["update"], 150250)
        self.assertEqual(restore(self.output, self.model, self.ema, self.optimizer, 251), 251)


class ToySource:
    """CPU analogue of the policy interface with deterministic endpoint noise."""

    device = torch.device("cpu")

    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False).eval()
        torch.nn.init.constant_(self.model.weight, 0.2)

    def condition(self, pair):
        return SimpleNamespace(**pair)

    def rollout(self, condition, seed, nfe):
        noise = torch.rand((1,), generator=torch.Generator().manual_seed(seed))
        endpoint = self.model(noise).detach()
        return endpoint, endpoint

    def loss(self, endpoint, condition, reference, seed, k):
        return (self.model.weight - endpoint).square().mean(), (self.model.weight - reference.weight).square().mean()


class ToyScorer:
    def __init__(self):
        self.last_wer_counts = {"edits": 0, "words": 1}

    def score(self, condition, wave):
        return {"text": wave.item(), "sync": 0.5, "spk": 0.5, "emo": 0.5}


class TrainingLoopTests(unittest.TestCase):
    @patch("aligndit.rl.train_awm.SAVE_EVERY", 2)
    def test_replayed_step_matches_and_dev_is_paired(self):
        pairs = [
            {
                "target_key": f"train/v/{i}",
                "reference_key": "train/v/ref",
                "target_text": "hello",
                "reference_text": "world",
                "seconds": 3,
            }
            for i in range(5)
        ]
        dev = formal_dev_pairs(pairs, 2, 666)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = SimpleNamespace(
                output=output,
                steps=3,
                seed=666,
                batch_conditions=2,
                same_conditions=1,
                group=4,
                nfe=32,
                mc=2,
                weights=[2, 1, 1, 1],
                lr=0.01,
                beta=0.1,
                ema_decay=0.95,
                eval_every=2,
                keep_eval_weights=True,
            )
            train(args, ToySource(), ToyScorer(), pairs, dev)
            final = output / "checkpoints/model_150003.pt"
            expected = torch.load(final, weights_only=True)
            retained = output / "checkpoints/model_150002.pt"
            self.assertEqual(torch.load(retained, weights_only=True)["update"], 150002)
            step_path = output / "train/step_000003.json"
            groups = json.loads(step_path.read_text())["groups"]
            final.unlink()
            step_path.unlink()
            train(args, ToySource(), ToyScorer(), pairs, dev)
            torch.testing.assert_close(torch.load(final, weights_only=True), expected)
            self.assertEqual(groups, json.loads(step_path.read_text())["groups"])
            self.assertEqual([g["protocol"] for g in groups], ["s1", "s2"])
            for step in (0, 2, 3):
                report = json.loads((output / "dev" / f"step_{step:06d}.json").read_text())
                for same, cross in zip(report["records"][::2], report["records"][1::2]):
                    self.assertEqual(same["target_key"], cross["target_key"])
                    self.assertEqual(same["candidates"][0]["seed"], cross["candidates"][0]["seed"])
            events = EventAccumulator(str(output / "events")).Reload()
            for key in ("wer_mixed_groups", "wer_untied_groups", "wer_perfect_groups"):
                self.assertEqual(events.Scalars("rollout/" + key)[-1].step, 3)
            for key in ("total", "policy", "fm", "reference_velocity"):
                self.assertEqual(events.Scalars("loss/" + key)[-1].step, 3)


if __name__ == "__main__":
    unittest.main()

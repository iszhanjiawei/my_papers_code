import tempfile
import unittest
from pathlib import Path

import torch

from aligndit.rl.experiment_data import relative_advantages, seed_for, stratified_sample
from aligndit.rl.train_awm import restore, save_checkpoint, update_ema


class GroupRewardTests(unittest.TestCase):
    def test_batch_scales_then_group_relative_signed_advantage(self):
        x = torch.tensor([[[0, 1, 2, 1], [1, 0.99, 2, 1], [2, 1.01, 2, 1]],
                          [[3, 2, 2, 0], [3, 5, 2, 0], [3, 3, 2, 0]]], dtype=torch.float64)
        adv, _, diag = relative_advantages(x, [2, 1, 1, 1])
        score = (2*x[:, :, 0] / x[:, :, 0].std(unbiased=False) + x[:, :, 1] / x[:, :, 1].std(unbiased=False)
                 + x[:, :, 3] / x[:, :, 3].std(unbiased=False))
        expected = (score - score.mean(1, keepdim=True)) / score.std(1, keepdim=True, unbiased=False)
        torch.testing.assert_close(adv, expected)
        self.assertEqual(diag["active_groups"], 2)
        self.assertEqual(diag["text_tied_fraction"], 0.5)

    def test_flat_group_and_change_of_units(self):
        x = torch.tensor([[[1, 3, 4, 0], [1, 3, 4, 0]], [[1, 3, 4, 1], [0, 5, 4, 0]]], dtype=torch.float64)
        adv, _, diag = relative_advantages(x, [1, 1, 1, 1])
        torch.testing.assert_close(adv[0], torch.zeros_like(adv[0]))
        self.assertEqual(diag["active_groups"], 1)
        transformed = x * torch.tensor([10., 1., 2., 0.1]) + 4
        actual, _, _ = relative_advantages(transformed, [1, 1, 1, 1])
        torch.testing.assert_close(adv, actual)

    def test_sampling_is_independent_reproducible(self):
        pairs = [{"seconds": i, "target_key": str(i)} for i in range(20)]
        selected = stratified_sample(pairs, 5, 42)
        self.assertEqual(selected, stratified_sample(pairs[::-1], 5, 42))
        self.assertEqual(len({p["seconds"] // 4 for p in selected}), 5)
        self.assertEqual(len({seed_for("roll", "video", i) for i in range(8)}), 8)
        self.assertNotEqual(seed_for("roll", "video", 0), seed_for("renoise", "video", 0))

    def test_ema_and_optimizer_resume(self):
        model, ema = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        ema.load_state_dict(model.state_dict())
        before = ema.weight.detach().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=0.05)
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        update_ema(ema, model, 0.8)
        torch.testing.assert_close(ema.weight, before*0.8 + model.weight*0.2)
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(Path(tmp), model, ema, opt, 1)
            new, avg = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
            new_opt = torch.optim.AdamW(new.parameters(), lr=1)
            self.assertEqual(restore(Path(tmp), new, avg, new_opt), 1)
            torch.testing.assert_close(new.weight, model.weight)
            torch.testing.assert_close(avg.weight, ema.weight)
            torch.testing.assert_close(new_opt.state[new.weight]["exp_avg"], opt.state[model.weight]["exp_avg"])
            # Release tensors backed by the temporary mmap before the filesystem removes the directory.
            new_opt.state.clear()

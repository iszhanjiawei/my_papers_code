"""CPU regressions for online GRID reward grouping, velocity updates and LoRA policies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from aligndit.rl import train_rl_dubber as trainer
from aligndit.rl.rl_adapters import adapter_state, install_adapters, load_adapter_state, set_policy, update_old
from aligndit.rl.rl_objective import gdpo_weights, risk_mask


class RLDubberTests(unittest.TestCase):
    def test_gdpo_normalizes_each_group_before_fusion_and_handles_ties(self):
        rewards = torch.tensor([[[0, 90, 1], [1, 30, 1], [2, 0, 1]],
                                [[4, 85, 3], [4, 90, 3], [6, 91, 3]]], dtype=torch.float32)
        coeff = [1., 0.4, 0.5]
        advantage, weights = gdpo_weights(rewards, coeff, reward_scale=1.)
        combined = torch.zeros_like(advantage)
        for i, group in enumerate(rewards):
            for column, weight in zip(group.T, coeff):
                combined[i] += weight * (column - column.mean()) / (column.std() + 1e-4)
        expected = (combined - combined.mean()) / (combined.std() + 1e-4)
        torch.testing.assert_close(advantage, expected)
        torch.testing.assert_close(weights, 0.5 + 0.5 * expected.clamp(-1, 1))
        ties, neutral = gdpo_weights(torch.full_like(rewards, 0.743), coeff)
        self.assertFalse(ties.any())
        self.assertTrue((neutral == 0.5).all())

    def test_microbatch_gradient_uses_full_candidate_and_risk_counts(self):
        # Two condition groups (3+3), with 0 and 2 risky candidates respectively.
        wer = torch.tensor([0.5, 0.2, 0.1, 1.2, 0.1, 0.1])
        sync = torch.tensor([0.7, 0.5, 0.8, 0.9, 0.4, 0.8])
        flagged = risk_mask(wer, sync, 0.5, 0.5)
        self.assertEqual(flagged.tolist(), [False, False, False, True, True, False])
        endpoints = torch.arange(1, 7, dtype=torch.float32)
        weights = torch.tensor([0.25, 0.75, 0., 1., 0.5, 0.2])
        cfg = SimpleNamespace(nft_beta=0.5, kl_alpha=0.25)
        fixed = SimpleNamespace(repeat_interleave=lambda n: SimpleNamespace(mask=torch.ones(n, 1, dtype=torch.bool)))

        def velocity(m, chunk, state, time):
            factor = {"current": m.theta, "old": 0.3, "reference": 0.1}[m.policy]
            return factor * state

        # Fixed forward-process samples isolate loss and gradient reduction from RNG grouping.
        with (
            patch.object(trainer, "set_policy", lambda m, name: setattr(m, "policy", name)),
            patch.object(trainer, "predict_velocity", velocity),
            patch.object(torch, "randn", lambda shape, **kw: torch.zeros(shape)),
            patch.object(torch, "rand", lambda n, **kw: torch.full((n,), 0.5)),
        ):
            for risks in (flagged, torch.zeros_like(flagged)):
                theta = torch.tensor(0.7, requires_grad=True)
                current, old, reference = [factor * endpoints / 2 for factor in (theta, 0.3, 0.1)]
                pos = (old + cfg.nft_beta * (current - old) - endpoints).square()
                neg = (old - cfg.nft_beta * (current - old) - endpoints).square()
                nft = (weights * pos + (1 - weights) * neg).mean()
                kl = ((current - reference).square() * risks).sum() / max(int(risks.sum()), 1)
                (nft + cfg.kl_alpha * kl).backward()
                for size in (1, 2, 3):
                    cfg.gradient_microbatch = size
                    model = SimpleNamespace(theta=theta.detach().clone().requires_grad_())
                    terms = torch.zeros(2)
                    for start in (0, 3):
                        rows = slice(start, start + 3)
                        terms += trainer.backward_group(
                            model, fixed, endpoints[rows, None, None], weights[rows], risks[rows],
                            len(endpoints), max(int(risks.sum()), 1), cfg, None,
                        )
                    torch.testing.assert_close(terms, torch.stack((nft, kl)).detach())
                    torch.testing.assert_close(model.theta.grad, theta.grad)

    def test_adapter_policy_isolation_ema_and_serialization(self):
        net = nn.Module()
        net.transformer_blocks = nn.ModuleList([nn.Linear(2, 2)])
        x = torch.eye(2)
        baseline = net.transformer_blocks[0](x).detach()
        a, b = install_adapters(net, rank=2)
        layer = net.transformer_blocks[0]
        self.assertFalse(layer.base.weight.requires_grad)
        with torch.no_grad():
            a.copy_(torch.eye(2))
            b.fill_(0.25)
        changed = layer(x).detach()
        torch.testing.assert_close(changed, baseline + 0.25)
        for policy in ("reference", "old"):
            set_policy(net, policy)
            torch.testing.assert_close(layer(x), baseline)

        update_old(net, 0.)
        synced = adapter_state(net)
        for factor in ("a", "b"):
            self.assertIs(synced[f"0.lora_{factor}"], synced[f"0.old_{factor}"])
        set_policy(net, "old")
        torch.testing.assert_close(layer(x), changed)
        with torch.no_grad():
            b.fill_(0.5)
        update_old(net, 0.5)
        unequal = adapter_state(net)
        self.assertIsNot(unequal["0.lora_b"], unequal["0.old_b"])
        self.assertFalse(torch.equal(unequal["0.lora_b"], unequal["0.old_b"]))
        with TemporaryDirectory() as root:
            for name, state in (("synced", synced), ("unequal", unequal)):
                path = Path(root) / (name + ".pt")
                torch.save(state, path)
                loaded = torch.load(path, weights_only=True, map_location="cpu")
                shared = loaded["0.lora_b"].data_ptr() == loaded["0.old_b"].data_ptr()
                self.assertEqual(shared, name == "synced")
                load_adapter_state(net, loaded)
                for policy, b_factor in (("old", "old_b"), ("current", "lora_b")):
                    set_policy(net, policy)
                    torch.testing.assert_close(layer(x), baseline + state["0." + b_factor].T)
                set_policy(net, "reference")
                torch.testing.assert_close(layer(x), baseline)


if __name__ == "__main__":
    unittest.main()

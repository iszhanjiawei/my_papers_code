"""Compare two policy ranks with a single global LoRA update using a tiny CPU model."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from aligndit.rl import train_rl_dubber as trainer


def compare_update(rank, store):
    torch.set_num_threads(1)
    cfg = SimpleNamespace(gradient_microbatch=2, reward_weights=[1, 1, 1], reward_scale=1.5,
                          normalization_eps=1.e-4, wer_threshold=.5, avsync_threshold=.5,
                          nft_beta=.7, kl_alpha=.2, max_grad_norm=1., old_decay=0.)
    draws = []
    def group(model, decoder, scorer, dataset, index, stats, config, generator):
        draws.append(index)
        fixed = SimpleNamespace(repeat_interleave=lambda n: SimpleNamespace(
            mask=torch.ones(n, 1, dtype=torch.bool)))
        clean = torch.tensor([2., 3., 1.]).view(3, 1, 1) + index
        # The first group has zero risky candidates. The second has two.
        wer = ([0., 0.2, 0.1], [0.0, 1.2, 0.0])[index]
        sync = ([.8, .9, .7], [1., .9, -.5])[index]
        spk = ([.1, .6, -.5], [.5, .2, .5])[index]
        scores = [dict(wer=w, text=1-min(1,w), sync=s, spk=k) for w,s,k in zip(wer, sync, spk)]
        return fixed, clean, scores, {"group": index}

    def predict(model, chunk, state, t):
        return state * {"current": model.theta, "old": .4, "reference": -.1}[model.policy]

    def one_update():
        model = nn.Module()
        model.theta = nn.Parameter(torch.tensor(.7))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
        metrics, audit = trainer.train_step(model, None, None, None, [0, 1], None, optimizer,
                                           list(model.parameters()), cfg, None)
        return model.theta.detach(), model.theta.grad, metrics, audit

    with (
        patch.object(torch, "autocast", lambda *args, **kwargs: nullcontext()),
        patch.object(trainer, "generate_group", group),
        patch.object(trainer, "predict_velocity", predict),
        patch.object(trainer, "set_policy", lambda model, kind: setattr(model, "policy", kind)),
        patch.object(trainer, "update_old"),
        patch.object(torch, "randn", lambda shape, **kw: torch.zeros(shape)),
        patch.object(torch, "rand", lambda n, **kw: torch.full((n,), .5)),
    ):
        expected_param, expected_grad, expected_metrics, expected_audit = one_update()
        assert draws == [0, 1]
        draws.clear()
        dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=2)
        try:
            param, grad, metrics, audit = one_update()
            assert draws == [rank]
            torch.testing.assert_close(param, expected_param)
            torch.testing.assert_close(grad, expected_grad)
            torch.testing.assert_close(metrics, expected_metrics)
            assert audit == expected_audit
            # Different ranks may have unused projections. A globally unused
            # tensor must also stay completely outside AdamW's weight decay.
            parameters = [nn.Parameter(torch.tensor([1.0])) for _ in range(3)]
            parameters[0].grad = torch.tensor([1.0 + rank])
            if rank:
                parameters[1].grad = torch.tensor([4.0])
            trainer.sum_gradients(parameters)
            assert [p.grad.item() if p.grad is not None else None for p in parameters] == [3., 4., None]
        finally:
            dist.destroy_process_group()


class DistributedRLDubberTest(unittest.TestCase):
    def test_complete_groups_and_global_gradients(self):
        with TemporaryDirectory() as tmp:
            mp.spawn(compare_update, args=(str(Path(tmp) / "store"),), nprocs=2)


if __name__ == "__main__":
    unittest.main()

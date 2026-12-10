"""The rollout replica must receive the current model, including non-float buffers."""

import unittest

import torch
from torch import nn

from aligndit.rl_parallel.worker import _SharedWeights


def _read_snapshots(shared, channel):
    replica = nn.Linear(2, 1, bias=False)
    try:
        for _ in range(2):
            channel.recv()
            shared.load(replica)
            channel.send(replica.weight.tolist())
    finally:
        channel.close()


class SharedWeightsTest(unittest.TestCase):
    def test_snapshots_include_buffers_and_round_trip_exactly(self):
        model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
        model.register_buffer("extra", torch.arange(6, dtype=torch.float64).reshape(2, 3).T)
        replica = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
        replica.register_buffer("extra", torch.zeros((3, 2), dtype=torch.float64))
        shared = _SharedWeights(model)
        for epoch in (1, 2):
            with torch.no_grad():
                model[0].weight.add_(epoch)
                model.extra.mul_(epoch)
                model[1].num_batches_tracked.fill_(epoch)
            shared.publish(model)
            shared.load(replica)
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, replica.state_dict()[name]), name)

    def test_spawned_replica_sees_each_new_snapshot(self):
        model = nn.Linear(2, 1, bias=False)
        shared = _SharedWeights(model)
        ctx = torch.multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_read_snapshots, args=(shared, child))
        proc.start()
        child.close()
        try:
            for value in (1.0, -0.75):
                with torch.no_grad():
                    model.weight.fill_(value)
                shared.publish(model)
                parent.send("load")
                self.assertTrue(parent.poll(30))
                self.assertEqual(parent.recv(), [[value, value]])
            proc.join(timeout=10)
            self.assertEqual(proc.exitcode, 0)
        finally:
            parent.close()
            if proc.is_alive():
                proc.terminate()
            proc.join()

    def test_mismatched_state_rejected(self):
        shared = _SharedWeights(nn.Linear(3, 4))
        with self.assertRaisesRegex(ValueError, "weight"):
            shared.load(nn.Linear(3, 5))

"""Four synchronized on-policy rollout lanes with co-located frozen Whisper scorers."""

import copy
from contextlib import ExitStack

import torch.multiprocessing as mp

from aligndit.rl.train_awm import generate
from aligndit.rl_parallel.worker import ParallelRollout, _SharedWeights
from aligndit.rl_six.parallel import _worker


class _Lane(ParallelRollout):
    """One remote policy and scorer; all lanes read the same published CPU snapshot."""

    def __init__(self, ctx, shared, args, device):
        options = copy.copy(args)
        options.rollout_policy_device = device
        options.rollout_reward_device = device
        self.connection, child = ctx.Pipe()
        self.pending = False
        self.process = ctx.Process(target=_worker, args=(child, shared, options),
                                   name=f"six-word-policy-{device}", daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def submit(self, jobs, *, nfe, retain):
        if self.pending or not self.process.is_alive():
            raise RuntimeError("Four-lane worker is busy or no longer running")
        self.connection.send((jobs, nfe, retain))
        self.pending = True


class FourLanePool(ExitStack):
    def __init__(self, args, model):
        super().__init__()
        self.shared = _SharedWeights(model)
        self.lanes = []
        ctx = mp.get_context("spawn")
        try:
            for device in args.devices[1:]:
                self.lanes.append(self.enter_context(_Lane(ctx, self.shared, args, device)))
            for lane in self.lanes:
                lane._receive("ready")
        except BaseException:
            self.close()
            raise


def collect_rollouts(source, scorer, jobs, nfe, retain, pool):
    """Shard by condition and restore the exact original optimizer accumulation order."""
    if not jobs:
        return
    lanes = len(pool.lanes) + 1
    pool.shared.publish(source.model)
    active = []
    for lane_index, lane in enumerate(pool.lanes, start=1):
        indices = list(range(lane_index, len(jobs), lanes))
        if indices:
            lane.submit([jobs[i] for i in indices], nfe=nfe, retain=retain)
            active.append((indices, lane))
    results = [None] * len(jobs)
    for index in range(0, len(jobs), lanes):
        pair, seeds = jobs[index]
        cond, endpoints, group = generate(source, scorer, pair, seeds, nfe, retain)
        results[index] = (cond if retain else None, endpoints, group)
    for indices, lane in active:
        for index, (endpoints, group) in zip(indices, lane.collect(), strict=True):
            pair, seeds = jobs[index]
            if (any(group[key] != pair[key] for key in ("target_key", "reference_key", "protocol", "target_text"))
                    or [c["seed"] for c in group["candidates"]] != seeds
                    or len(endpoints) != (len(seeds) if retain else 0)):
                raise ValueError("Four-lane worker returned a different condition, candidate or endpoint count")
            results[index] = (source.condition(pair) if retain else None, endpoints, group)
    yield from results

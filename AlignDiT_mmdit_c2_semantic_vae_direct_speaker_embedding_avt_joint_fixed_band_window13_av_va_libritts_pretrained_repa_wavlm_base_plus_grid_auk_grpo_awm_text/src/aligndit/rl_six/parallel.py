"""Secondary rollout replica with the independent six-word scorer."""

import traceback

import torch
import torch.multiprocessing as mp

from aligndit.rl.awm_model import build_source
from aligndit.rl.train_awm import generate
from aligndit.rl_parallel.worker import ParallelRollout, _SharedWeights
from aligndit.rl_six.six_word_reward import SixWordRewardScorer


def _worker(connection, shared, args):
    scorer = None
    try:
        device = torch.device(args.rollout_policy_device)
        torch.cuda.set_device(device)
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
        source = build_source(args.data_root, device, args.checkpoint)
        source.model.eval().requires_grad_(False)
        scorer = SixWordRewardScorer(args.data_root, None, torch.device(args.rollout_reward_device))
        connection.send(("ready", None))
        while True:
            request = connection.recv()
            if request is None:
                break
            jobs, nfe, retain = request
            shared.load(source.model)
            results = []
            for pair, seeds in jobs:
                _, endpoints, group = generate(source, scorer, pair, seeds, nfe, retain)
                results.append(([ep.numpy() for ep in endpoints], group))
            connection.send(("result", results))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (EOFError, OSError):
            pass
    finally:
        if scorer is not None:
            scorer.close()
        connection.close()


class SixWordRollout(ParallelRollout):
    def __init__(self, args, model):
        self.shared = _SharedWeights(model)
        ctx = mp.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.pending = False
        self.process = ctx.Process(target=_worker, args=(child, self.shared, args),
                                   name="grid-six-word-rollout", daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()
        try:
            self._receive("ready")
        except BaseException:
            self.close()
            raise

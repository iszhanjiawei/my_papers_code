"""Four on-policy rollout lanes with independent Whisper transcription and timing."""

from contextlib import ExitStack
from pathlib import Path
import traceback

import torch
import torch.multiprocessing as mp

from aligndit.rl.awm_model import build_source
from aligndit.rl.train_awm import generate
from aligndit.rl_parallel.worker import _SharedWeights
from aligndit.rl_grid_word_local.acoustic_timing import measure_acoustic_word_times
from aligndit.rl_six.six_word_reward import SixWordRewardScorer
from aligndit.rl_six_fourlane.parallel import _Lane


class WordTimeScorer(SixWordRewardScorer):
    """Use the official free decode; measure timings separately on training pairs."""

    def __init__(self, data_root, cache_root, device):
        super().__init__(data_root, cache_root, device)
        self.data_root = Path(data_root)

    def score(self, pair, wave):
        result = super().score(pair, wave)
        result["grid_word_times"] = [None] * 6
        if pair.get("measure_word_times", False) and not (result["insertions"] or result["deletions"]):
            result["grid_word_times"] = measure_acoustic_word_times(
                self.data_root, pair["target_key"], wave, pair["word_spans"],
            )
        return result


def _rollout_worker(connection, shared, args, device):
    scorer = None
    try:
        device = torch.device(device)
        torch.cuda.set_device(device)
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
        source = build_source(args.data_root, device, args.checkpoint)
        source.model.eval().requires_grad_(False)
        scorer = WordTimeScorer(args.data_root, None, device)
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


class _WordTimeLane(_Lane):
    def __init__(self, ctx, shared, args, device):
        self.connection, child = ctx.Pipe()
        self.pending = False
        self.process = ctx.Process(target=_rollout_worker, args=(child, shared, args, device),
                                   name=f"grid-word-local-{device}", daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()


class WordTimeLanePool(ExitStack):
    def __init__(self, args, model):
        super().__init__()
        self.shared = _SharedWeights(model)
        self.lanes = []
        ctx = mp.get_context("spawn")
        try:
            for device in args.devices[1:]:
                self.lanes.append(self.enter_context(_WordTimeLane(ctx, self.shared, args, device)))
            for lane in self.lanes:
                lane._receive("ready")
        except BaseException:
            self.close()
            raise

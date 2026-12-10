"""Persistent second-device rollouts for an on-policy GRID AWM update."""

from __future__ import annotations

import shutil
import traceback
from pathlib import Path

import torch
import torch.multiprocessing as mp


class _SharedWeights:
    """Keep one CPU snapshot, packed by dtype, across requests and processes."""

    def __init__(self, model):
        state = model.state_dict()
        self.schema = [(name, tensor.shape, tensor.dtype) for name, tensor in state.items()]
        sizes = {}
        required = 0
        for tensor in state.values():
            sizes[tensor.dtype] = sizes.get(tensor.dtype, 0) + tensor.numel()
            required += tensor.numel() * tensor.element_size()
        free = shutil.disk_usage("/dev/shm").free
        if required > free:
            raise RuntimeError(f"Rollout needs {required} shared-memory bytes, {free} available")
        self.buffers = {dtype: torch.empty(numel, dtype=dtype, device="cpu").share_memory_()
                        for dtype, numel in sizes.items()}

    def _views(self, model):
        state = model.state_dict()
        offsets = dict.fromkeys(self.buffers, 0)
        if len(state) != len(self.schema):
            raise ValueError("Replica and trainer have different state dicts")
        for name, shape, dtype in self.schema:
            tensor = state[name]
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(f"Replica and trainer differ at {name}")
            count = tensor.numel()
            view = self.buffers[dtype].narrow(0, offsets[dtype], count).view(shape)
            offsets[dtype] += count
            yield tensor, view

    @torch.no_grad()
    def publish(self, model):
        for tensor, view in self._views(model):
            view.copy_(tensor, non_blocking=True)
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()

    @torch.no_grad()
    def load(self, model):
        for tensor, view in self._views(model):
            tensor.copy_(view, non_blocking=True)
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()


def _worker(connection, shared, data_root, checkpoint, policy_device, reward_device, seed, precision):
    from aligndit.rl.awm_model import build_source
    from aligndit.rl.rewards import RewardScorer
    from aligndit.rl.train_awm import generate

    scorer = None
    try:
        torch.cuda.set_device(policy_device)
        torch.manual_seed(seed)
        torch.set_float32_matmul_precision(precision)
        source = build_source(data_root, torch.device(policy_device), checkpoint)
        source.model.eval().requires_grad_(False)
        scorer = RewardScorer(data_root, None, torch.device(reward_device))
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
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        if scorer is not None:
            scorer.close()
        connection.close()


class ParallelRollout:
    """Run one shard while the trainer generates the other shard locally.

    The caller must collect each result before it publishes any new weights.
    Jobs are (pair, candidate_seeds) tuples. Results preserve both group and
    candidate order. Each result contains (CPU endpoints, scored group).
    """

    def __init__(self, args, model, policy_device, reward_device):
        self.shared = _SharedWeights(model)
        ctx = mp.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.pending = False
        self.process = ctx.Process(
            target=_worker,
            args=(child, self.shared, Path(args.data_root), Path(args.checkpoint),
                  str(policy_device), str(reward_device), args.seed, torch.get_float32_matmul_precision()),
            name="grid-rollout", daemon=True,
        )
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

    def _receive(self, expected):
        try:
            kind, value = self.connection.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"Rollout worker exited (exit code {self.process.exitcode})") from exc
        if kind == "error":
            raise RuntimeError(f"Rollout worker failed:\n{value}")
        if kind != expected:
            raise RuntimeError(f"Expected {expected} from rollout worker, received {kind}")
        return value

    def submit(self, model, jobs, *, nfe, retain=True):
        if self.pending:
            raise RuntimeError("Collect the previous rollout before publishing another snapshot")
        if not self.process.is_alive():
            raise RuntimeError(f"Rollout worker is not running (exit code {self.process.exitcode})")
        self.shared.publish(model)
        self.connection.send((list(jobs), nfe, retain))
        self.pending = True

    def collect(self):
        if not self.pending:
            raise RuntimeError("No submitted rollout to collect")
        try:
            results = self._receive("result")
            return [([torch.from_numpy(ep) for ep in endpoints], group) for endpoints, group in results]
        finally:
            self.pending = False

    def close(self):
        if self.connection.closed:
            return
        try:
            if self.process.is_alive() and not self.pending:
                try:
                    self.connection.send(None)
                except OSError:
                    pass
                self.process.join(timeout=15)
        finally:
            self.connection.close()
            if self.process.is_alive():
                self.process.terminate()
            self.process.join()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

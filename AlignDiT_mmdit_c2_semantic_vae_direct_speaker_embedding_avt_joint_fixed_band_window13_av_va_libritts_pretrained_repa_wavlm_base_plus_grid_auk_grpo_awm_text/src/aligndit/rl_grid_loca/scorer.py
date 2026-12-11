"""Training-only LoCA timing and clean-speech ASR verification on each rollout lane."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import re
import traceback

import torch
import torch.multiprocessing as mp
import torchaudio

from aligndit.rl.awm_model import build_source
from aligndit.rl.experiment_data import GRID_CACHE_NAME
from aligndit.rl.train_awm import generate
from aligndit.rl_grid_word_local.acoustic_timing import measure_acoustic_word_times
from aligndit.rl_parallel.worker import _SharedWeights
from aligndit.rl_six.six_word_reward import SixWordRewardScorer
from aligndit.rl_six_fourlane.parallel import _Lane

# These training-only mining shards used the same free Whisper-large-v3
# English beam-5 decoding on the same original 16 kHz PCM recordings.
_REAL_SHARDS = {
    "shard0.jsonl": "b18b88057a01a2ffc2b1ba35782c15d214432d4a4d83dd0197bc1727dc8d3332",
    "shard1.jsonl": "ac0c00aec2e65e5a2a3654f76b57885478597f8446b37d4d1f5ff988c08176f8",
}


class LoCATimeScorer(SixWordRewardScorer):
    def __init__(self, data_root, cache_root, device):
        super().__init__(data_root, cache_root, device)
        self.data_root = Path(data_root)
        self.real_transcripts = {}
        mining = Path(__file__).resolve().parents[3] / "runs/grid_focus_mining"
        for name, expected in _REAL_SHARDS.items():
            path = mining / name
            if not path.is_file():
                continue
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                continue  # Obtain the transcript from this lane's own ASR on demand.
            for line in data.splitlines():
                row = json.loads(line)
                self.real_transcripts[(row["target_key"], row["target_text"])] = row["real"]["hypothesis"]

    def _real_hypothesis(self, pair):
        key, text = pair["target_key"], pair["target_text"]
        match = re.fullmatch(r"grid/(s[0-9]+)/([a-zA-Z0-9]+)", key)
        if not match:
            raise ValueError(f"Invalid GRID training key {key!r}")
        identity = (key, text)
        if identity not in self.real_transcripts:
            speaker, clip = match.groups()
            path = self.data_root / GRID_CACHE_NAME / "audio/train" / speaker / (clip + ".wav")
            wave, rate = torchaudio.load(str(path))
            if rate != 16000 or wave.shape[0] != 1:
                raise ValueError(f"Expected 16 kHz mono training audio at {path}")
            self.real_transcripts[identity] = super().score(pair, wave[0])["hypothesis"]
        return self.real_transcripts[identity]

    def score(self, pair, wave):
        result = super().score(pair, wave)
        if pair.get("measure_word_times", False):
            result["grid_word_times"] = measure_acoustic_word_times(
                self.data_root, pair["target_key"], wave, pair["word_spans"],
            )
            result["loca_real_hypothesis"] = self._real_hypothesis(pair)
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
        scorer = LoCATimeScorer(args.data_root, None, device)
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


class _LoCALane(_Lane):
    def __init__(self, ctx, shared, args, device):
        self.connection, child = ctx.Pipe()
        self.pending = False
        self.process = ctx.Process(target=_rollout_worker, args=(child, shared, args, device),
                                   name=f"grid-loca-{device}", daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()


class LoCATimeLanePool(ExitStack):
    def __init__(self, args, model):
        super().__init__()
        self.shared = _SharedWeights(model)
        self.lanes = []
        ctx = mp.get_context("spawn")
        try:
            for device in args.devices[1:]:
                self.lanes.append(self.enter_context(_LoCALane(ctx, self.shared, args, device)))
            for lane in self.lanes:
                lane._receive("ready")
        except BaseException:
            self.close()
            raise

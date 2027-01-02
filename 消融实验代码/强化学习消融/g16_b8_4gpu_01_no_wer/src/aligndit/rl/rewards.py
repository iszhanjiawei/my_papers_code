"""Score 16 kHz target-only VoxDub rollouts with the four frozen reward models."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import torch
import torchaudio


class RewardScorer:
    """Keep the four frozen models in a persistent, isolated evaluation process."""

    def __init__(self, data_root: Path, cache_root: Path, device: torch.device):
        self.data_root = Path(data_root).resolve()
        self.cache_root = Path(cache_root).resolve()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The AV-HuBERT and Whisper evaluators require a CUDA device")
        self.worker = None
        self.last_wer_counts = None

    def _start(self):
        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        prefix = os.environ.get("ROOT_PREFIX", "")
        python = os.environ.get("ALIGNDIT_REWARD_PYTHON", prefix + "/zjw524/ENTER/envs/aligndit/bin/python")
        source = Path(__file__).resolve().parents[2]
        fairseq = self.data_root / "av_hubert/fairseq/fairseq"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(source), str(fairseq), env.get("PYTHONPATH", "")])
        env.setdefault("OMP_NUM_THREADS", "1")
        # The frozen evaluators must not join the distributed training rendezvous.
        for key in list(env):
            if key.startswith("TORCHELASTIC_") or key in {"RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}:
                env.pop(key)
        gpu = env["CUDA_VISIBLE_DEVICES"].split(",")[index]
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["REWARD_GPU_ID"] = gpu
        index = 0
        self.worker = subprocess.Popen(
            [python, "-u", "-m", "aligndit.rl.reward_worker", str(self.data_root), str(self.cache_root), str(index)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )

    def close(self):
        if self.worker is not None:
            if self.worker.stdin:
                self.worker.stdin.close()
            self.worker.wait()
            self.worker.stdout.close()
            self.worker = None

    def score(self, condition, wave: torch.Tensor) -> dict[str, float]:
        """Return signed 1-WER, joint AV cosine, cross-reference SV and target emotion cosine."""
        if wave.ndim != 1 or not wave.numel() or not torch.isfinite(wave).all():
            raise ValueError("Reward scoring expects a finite nonempty mono waveform at 16 kHz")
        target = condition.target_key
        if self.worker is None:
            self._start()
        with tempfile.TemporaryDirectory(prefix="aligndit-reward-") as temp:
            path = Path(temp) / "candidate.wav"
            # Quantize exactly as the project's evaluated WAV outputs (also used by AV logfbank).
            torchaudio.save(
                str(path), wave.detach().float().cpu().unsqueeze(0), 16000, encoding="PCM_S", bits_per_sample=16
            )
            request = {
                "target_key": target,
                "reference_key": condition.reference_key,
                "target_audio": str(condition.target_audio),
                "reference_audio": str(condition.reference_audio),
                "mouth": str(condition.mouth),
                "wave": str(path),
                "text": condition.target_text,
            }
            self.worker.stdin.write(json.dumps(request) + "\n")
            self.worker.stdin.flush()
            response = self.worker.stdout.readline()
        if not response:
            raise RuntimeError(f"Reward worker exited with status {self.worker.wait()} while scoring {target}")
        record = json.loads(response)
        if "error" in record:
            raise RuntimeError(f"Failed to score {target}: {record['error']}")
        self.last_wer_counts = record["wer_counts"]
        return record["rewards"]

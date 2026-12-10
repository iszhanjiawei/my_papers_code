"""Send AuK target waveforms to the persistent GRID text-only reward worker."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch
import torchaudio


class RewardScorer:
    def __init__(self, data_root: Path, cache_root: Path, device: torch.device):
        self.asr_path = Path(data_root).resolve() / "faster-whisper-large-v3"
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The pinned Whisper reward uses CUDA FP16")
        self.worker = None

    def _start(self):
        python = os.environ.get(
            "ALIGNDIT_REWARD_PYTHON",
            os.environ.get("ROOT_PREFIX", "") + "/zjw524/ENTER/envs/aligndit/bin/python",
        )
        env = os.environ.copy()
        source = Path(__file__).resolve().parents[2]
        env["PYTHONPATH"] = str(source) + os.pathsep + env.get("PYTHONPATH", "")
        index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.worker = subprocess.Popen(
            [python, "-u", "-m", "aligndit.rl.reward_worker", str(self.asr_path), str(index)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )

    def score(self, pair: dict, wave: torch.Tensor) -> dict:
        if wave.ndim != 1 or not wave.numel() or not torch.isfinite(wave).all():
            raise ValueError("GRID reward expects a finite, nonempty mono waveform")
        if self.worker is None:
            self._start()
        with tempfile.TemporaryDirectory(prefix="grid-auk-wer-") as tmp:
            path = Path(tmp) / "candidate.wav"
            torchaudio.save(str(path), wave.detach().float().cpu().unsqueeze(0),
                            16000, encoding="PCM_S", bits_per_sample=16)
            request = {"wave": str(path), "target": pair["target_text"]}
            self.worker.stdin.write(json.dumps(request) + "\n")
            self.worker.stdin.flush()
            line = self.worker.stdout.readline()
            if not line:
                raise RuntimeError(f"Whisper reward worker exited with status {self.worker.wait()}")
            result = json.loads(line)
            if "error" in result:
                raise RuntimeError(f"Whisper scoring failed for {pair['target_key']}: {result['error']}")
            return result

    def close(self):
        if self.worker is not None:
            try:
                self.worker.stdin.close()
            except BrokenPipeError:
                pass
            self.worker.wait()
            self.worker.stdout.close()
            self.worker = None

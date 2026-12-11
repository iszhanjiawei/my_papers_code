"""Score target-only, 16 kHz candidate audio using the project's evaluation models."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torchaudio


class RewardScorer:
    """Run Whisper, AV-HuBERT and the WavLM speaker encoder on one reward GPU."""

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
        python = os.environ.get("ALIGNDIT_REWARD_PYTHON", sys.executable)
        source = Path(__file__).resolve().parents[2]
        fairseq = self.data_root / "av_hubert/fairseq/fairseq"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(source), str(fairseq), env.get("PYTHONPATH", "")])
        env["PATH"] = os.pathsep.join([str(Path(python).parent), env.get("PATH", "")])
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[variable] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        self.worker = subprocess.Popen(
            [python, "-u", "-m", "aligndit.rl.reward_worker", str(self.data_root),
             str(self.cache_root), str(index)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )

    def close(self):
        if self.worker is not None:
            if self.worker.stdin:
                self.worker.stdin.close()
            self.worker.wait()
            self.worker.stdout.close()
            self.worker = None

    def score(self, pair: dict, wave: torch.Tensor) -> dict[str, float]:
        """Return raw WER for the risk mask, plus the text, sync and spk rewards."""
        if wave.ndim != 1 or not wave.numel() or not torch.isfinite(wave).all():
            raise ValueError("Reward scoring expects a finite nonempty mono waveform at 16 kHz")
        target = pair["target_key"]
        if self.worker is None:
            self._start()
        with tempfile.TemporaryDirectory(prefix="aligndit-reward-") as temp:
            path = Path(temp) / "candidate.wav"
            # Quantize exactly as the project's evaluated WAV outputs (also used by AV logfbank).
            torchaudio.save(str(path), wave.detach().float().cpu().unsqueeze(0), 16000,
                            encoding="PCM_S", bits_per_sample=16)
            request = {"target_key": target, "reference_key": pair["reference_key"],
                       "wave": str(path), "num_samples": wave.numel(), "text": pair["target_text"]}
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

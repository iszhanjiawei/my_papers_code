"""Score target-only, 16 kHz candidate audio using the project's evaluation models."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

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
        self.training_texts = None
        self._mouth_key = None
        self._mouth_path = None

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

    def _text(self, pair):
        if "target_text" in pair:
            return pair["target_text"]
        if self.training_texts is None:
            manifest = self.data_root / "CelebVDub_svae1000k_sample_seed666_fp32/manifests/train.jsonl"
            with manifest.open() as handle:
                rows = (json.loads(line) for line in handle)
                self.training_texts = {row["utterance_key"]: row["text"] for row in rows}
        return self.training_texts[pair["target_key"]]

    def score(self, pair: dict, wave: torch.Tensor) -> dict[str, float]:
        """Return signed 1-WER, joint AV cosine, cross-reference SV and target emotion cosine."""
        from aligndit.rl.mouths import ensure_mouth

        if wave.ndim != 1 or not wave.numel() or not torch.isfinite(wave).all():
            raise ValueError("Reward scoring expects a finite nonempty mono waveform at 16 kHz")
        target = pair["target_key"]
        if target != self._mouth_key:
            if target.startswith("speakervid/"):
                self._mouth_path = Path(pair["mouth_video"])
            else:
                self._mouth_path = ensure_mouth(self.data_root, self.cache_root, target)
            self._mouth_key = target
        text = self._text(pair)
        if self.worker is None:
            self._start()
        with tempfile.TemporaryDirectory(prefix="aligndit-reward-") as temp:
            path = Path(temp) / "candidate.wav"
            # Quantize exactly as the project's evaluated WAV outputs (also used by AV logfbank).
            torchaudio.save(str(path), wave.detach().float().cpu().unsqueeze(0), 16000,
                            encoding="PCM_S", bits_per_sample=16)
            request = {"target_key": target, "reference_key": pair["reference_key"],
                       "mouth": str(self._mouth_path), "wave": str(path), "text": text}
            if target.startswith("speakervid/"):
                request.update(target_audio=str(pair["target_audio"]), reference_audio=str(pair["reference_audio"]))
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


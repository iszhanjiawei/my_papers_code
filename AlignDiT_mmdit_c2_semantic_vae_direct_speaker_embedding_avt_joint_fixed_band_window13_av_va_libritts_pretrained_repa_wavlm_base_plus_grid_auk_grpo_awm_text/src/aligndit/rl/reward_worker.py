"""Whisper reward for GRID. Free transcription and teacher-forced scoring are separate."""
from __future__ import annotations

from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
import traceback

import jiwer
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.tokenizer import Tokenizer

from aligndit.script.eval.grid_s1_common import normalize_text


def mean_word_nll(token_probabilities, word_tokens):
    probs = np.asarray(token_probabilities, dtype=np.float64)
    lengths = [len(tokens) for tokens in word_tokens]
    if len(lengths) != 6 or min(lengths) < 1 or probs.shape != (sum(lengths),):
        raise ValueError("Expected nonempty token sequences for all six target words")
    if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1.001):
        raise ValueError("Invalid Whisper target-token probabilities")
    nll = -np.log(np.clip(probs, 1e-12, 1.0))
    word_sums = np.add.reduceat(nll, np.cumsum([0] + lengths[:-1]))
    return float(np.mean(word_sums / lengths))


class WhisperTextReward:
    def __init__(self, checkpoint, device_index):
        self.whisper = WhisperModel(
            str(checkpoint), device="cuda", device_index=device_index,
            compute_type="float16", cpu_threads=4, local_files_only=True,
        )
        self.tokenizer = Tokenizer(
            self.whisper.hf_tokenizer, self.whisper.model.is_multilingual,
            task="transcribe", language="en",
        )

    def target_nll(self, waveform, target_words):
        # Same target representation used by the frozen 100k reward diagnostic.
        canonical = " " + " ".join(target_words)
        token_ids = self.tokenizer.encode(canonical)
        word_tokens = [self.tokenizer.encode(" " + word) for word in target_words]
        if [tid for group in word_tokens for tid in group] != token_ids or self.tokenizer.decode(token_ids) != canonical:
            raise ValueError("Whisper token boundaries do not reproduce the target words")

        extractor = self.whisper.feature_extractor
        features = extractor(waveform)
        frames = features.shape[-1] - extractor.nb_max_frames
        if not 0 < frames <= extractor.nb_max_frames:
            raise ValueError(f"GRID target must fit one Whisper window, got {frames} frames")
        encoded = self.whisper.encode(features[:, :extractor.nb_max_frames])
        aligned = self.whisper.model.align(encoded, self.tokenizer.sot_sequence, [token_ids], frames)[0]
        return mean_word_nll(aligned.text_token_probs, word_tokens)

    def score(self, waveform_path, target):
        truth = normalize_text(target)
        target_words = truth.split()
        if len(target_words) != 6:
            raise ValueError(f"Expected a six-word GRID target, got {truth!r}")
        waveform = decode_audio(str(waveform_path), sampling_rate=16000)
        segments, _ = self.whisper.transcribe(waveform, language="en", beam_size=5)
        raw = " ".join(segment.text.strip() for segment in segments)
        hypothesis = normalize_text(raw)
        counts = jiwer.process_words(truth, hypothesis)
        edits = counts.substitutions + counts.deletions + counts.insertions
        nll = self.target_nll(waveform, target_words)
        q = math.exp(-nll)
        return {
            "reward": -edits + 0.25 * q, "edits": edits, "words": len(target_words),
            "substitutions": counts.substitutions, "deletions": counts.deletions,
            "insertions": counts.insertions, "q": q, "mean_target_nll": nll,
            "hypothesis": hypothesis, "raw_hypothesis": raw,
        }


def main():
    checkpoint, index = sys.argv[1:]
    reply = sys.stdout
    with redirect_stdout(sys.stderr):
        scorer = WhisperTextReward(Path(checkpoint), int(index))
        for line in sys.stdin:
            try:
                request = json.loads(line)
                result = scorer.score(request["wave"], request["target"])
            except Exception as exc:
                traceback.print_exc()
                print(json.dumps({"error": str(exc)}), file=reply, flush=True)
                raise
            print(json.dumps(result, allow_nan=False), file=reply, flush=True)


if __name__ == "__main__":
    main()

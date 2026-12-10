"""Free Whisper transcription and word alignment for six-word GRID post-training."""
from __future__ import annotations

from contextlib import redirect_stdout
import json
import sys

import jiwer
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

from aligndit.script.eval.grid_s1_common import normalize_text


FOCUS_WORDS = frozenset({"bin", "lay", "red", "place", "green", "white"})


def align_transcript(target, raw_hypothesis):
    truth = normalize_text(target)
    target_words = truth.split()
    if len(target_words) != 6 or len(set(target_words)) != 6:
        raise ValueError(f"Expected six distinct GRID target words, got {truth!r}")
    hypothesis = normalize_text(raw_hypothesis)
    alignment = jiwer.process_words(truth, hypothesis)
    correct_slots = {index for chunk in alignment.alignments[0] if chunk.type == "equal"
                     for index in range(chunk.ref_start_idx, chunk.ref_end_idx)}
    return {
        "edits": alignment.substitutions + alignment.deletions + alignment.insertions,
        "substitutions": alignment.substitutions,
        "deletions": alignment.deletions,
        "insertions": alignment.insertions,
        "words": len(target_words),
        "focus_correct": {word: index in correct_slots for index, word in enumerate(target_words)
                          if word in FOCUS_WORDS},
        "hypothesis": hypothesis,
        "raw_hypothesis": raw_hypothesis,
    }


def main():
    checkpoint, index = sys.argv[1:]
    reply = sys.stdout
    with redirect_stdout(sys.stderr):
        whisper = WhisperModel(checkpoint, device="cuda", device_index=int(index),
                               compute_type="float16", cpu_threads=4, local_files_only=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                waveform = decode_audio(request["wave"], sampling_rate=16000)
                segments, _ = whisper.transcribe(waveform, language="en", beam_size=5)
                raw = " ".join(segment.text.strip() for segment in segments)
                result = align_transcript(request["target"], raw)
            except Exception as exc:
                print(json.dumps({"error": str(exc)}), file=reply, flush=True)
                raise
            print(json.dumps(result, allow_nan=False), file=reply, flush=True)


if __name__ == "__main__":
    main()

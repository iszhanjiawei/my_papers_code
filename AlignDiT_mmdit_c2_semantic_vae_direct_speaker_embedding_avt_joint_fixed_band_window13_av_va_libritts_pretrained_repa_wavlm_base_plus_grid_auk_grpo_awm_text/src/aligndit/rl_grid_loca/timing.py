"""Project GRID word decisions onto reliable target speech frames for LoCA."""
from functools import lru_cache
from pathlib import Path

import jiwer
import torch

from aligndit.rl_grid_word_local.objective import SLOTS, _intersection
from aligndit.script.eval.grid_s1_common import normalize_text


@lru_cache(maxsize=1)
def _homophones():
    rows = Path(__file__).with_name("grid_homophones.tsv").read_text(encoding="utf-8").splitlines()
    return {word: frozenset(variants.split()) for word, variants in
            (row.split("\t") for row in rows if row and not row.startswith("#"))}


def _aligned_slots(truth, hypothesis):
    """Return ASR words at reference positions; abstain near insert/delete boundaries."""
    alignment = jiwer.process_words(truth, hypothesis)
    hyp = hypothesis.split()
    mapped = [None] * SLOTS
    uncertain = set()
    for chunk in alignment.alignments[0]:
        start, stop = chunk.ref_start_idx, chunk.ref_end_idx
        if chunk.type in ("insert", "delete"):
            # An insertion has no reference interval. A deleted word has no
            # generated interval. Both make the immediately adjoining edges uncertain.
            uncertain.update(range(max(0, start - 1), min(SLOTS, stop + 1)))
        else:
            mapped[start:stop] = hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]
    for slot in uncertain:
        mapped[slot] = None
    edits = alignment.substitutions + alignment.insertions + alignment.deletions
    return mapped, edits


def frame_labels(target_text, candidate, word_spans, target_frames):
    """Return int8 target-frame labels: 1 unflagged, 0 erroneous, -1 abstention.

    GRID training supplies the same free ASR transcript on the human recording
    under loca_real_hypothesis. An unverified transcript receives no local
    labels, including when replaying logs created before this field existed.
    """
    truth = normalize_text(target_text)
    target = truth.split()
    if len(target) != SLOTS or len(word_spans) != SLOTS or target_frames <= 0:
        raise ValueError("Expected six GRID slots and a nonempty target")
    last = 0
    for left, right in word_spans:
        if int(left) != left or int(right) != right or not last <= left < right <= target_frames:
            raise ValueError("Invalid GRID reference span")
        last = right
    observed, edits = _aligned_slots(truth, candidate["hypothesis"])
    if candidate["edits"] != edits:
        raise ValueError("Local alignment and sentence edits disagree")
    real = candidate.get("loca_real_hypothesis")
    labels = torch.full((target_frames,), -1, dtype=torch.int8)
    times = candidate.get("grid_word_times")
    if times is None or real is None:
        return labels
    verified = _aligned_slots(truth, real)[0]
    if len(times) != SLOTS:
        raise ValueError("Expected six GRID time intervals or explicit missing values")
    homophones = _homophones()
    for slot, (word, found, ref, timing) in enumerate(zip(target, observed, word_spans, times, strict=True)):
        if verified[slot] != word or found is None or found in homophones[word]:
            continue
        window = _intersection(ref, timing)
        if window is not None:
            left, right = window
            labels[left:right] = int(found == word)
    return labels

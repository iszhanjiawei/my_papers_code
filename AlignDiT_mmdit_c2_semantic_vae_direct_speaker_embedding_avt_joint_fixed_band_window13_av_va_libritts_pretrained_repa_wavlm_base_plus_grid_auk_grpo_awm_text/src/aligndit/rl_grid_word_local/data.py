"""GRID train-only word boundaries and deterministic fresh/hard condition sampling."""
from __future__ import annotations

import json
import random
import tarfile
from collections import defaultdict, deque
from pathlib import Path

from aligndit.rl.experiment_data import GRID_CACHE_NAME, seed_for, with_protocol


def _frame_spans(lines, text, frames, key):
    """Map 25 kHz annotation boundaries to the nearest 40 Hz boundary."""
    tokens, spans = [], []
    previous = 0
    for line in lines:
        start, end, word = line.decode('ascii').split()
        start, end = int(start), int(end)
        if not previous <= start < end:
            raise ValueError(f'Invalid word boundary in {key}: {line!r}')
        previous = end
        if word in ('sil', 'sp'):
            continue
        if end > frames * 625:
            raise ValueError(f'Spoken word extends beyond target frames: {key} {word}')
        left, right = (start + 312) // 625, (end + 312) // 625
        if not 0 <= left < right <= frames:
            raise ValueError(f'Empty/out-of-range word span: {key} {word}')
        tokens.append(word)
        spans.append((left, right))
    if len(spans) != 6 or tokens != text.split():
        raise ValueError(f'Alignment and transcript differ for {key}: {tokens} / {text}')
    return spans


def load_word_spans(data_root, pairs, align_root=None):
    """Read only the requested GRID train utterances; silence is outside all spans."""
    data_root = Path(data_root)
    if align_root is None:
        align_root = data_root.parent.parent / 'datasets/Grid_Dataset/Grid_dataset_Raw/Grid_True_Txt'
    align_root = Path(align_root)
    targets = {pair['target_key']: pair['target_text'] for pair in pairs}
    by_speaker = defaultdict(dict)
    manifest = data_root / GRID_CACHE_NAME / 'manifests/train.jsonl'
    with manifest.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = row['utterance_key']
            if key not in targets:
                continue
            frames = row['latent_frames']
            source = row['source']
            if (row['text'] != targets[key] or row['split'] != 'train'
                    or row['sample_rate'] != 16000
                    or (row['original_num_samples'] + 399) // 400 != frames
                    or any(source[k] != 0 for k in ('audio_start_seconds', 'video_start_seconds', 'audio_offset_seconds'))):
                raise ValueError(f'Unsupported timebase or target for {key}')
            by_speaker[row['speaker']][key] = frames

    result = {}
    for speaker, frame_counts in sorted(by_speaker.items()):
        with tarfile.open(align_root / f'{speaker}.tar', mode='r:') as archive:
            for entry in archive:
                if not entry.isfile() or not entry.name.endswith('.align'):
                    continue
                key = f'grid/{speaker}/{Path(entry.name).stem}'
                if key not in frame_counts:
                    continue
                if key in result:
                    raise ValueError(f'Duplicate word alignment: {key}')
                with archive.extractfile(entry) as lines:
                    result[key] = _frame_spans(lines, targets[key], frame_counts[key], key)
    missing = targets.keys() - result.keys()
    if missing:
        raise ValueError(f'{len(missing)} GRID train alignments missing, including {min(missing)}')
    return result


class OnlineConditionSampler:
    """Six fresh targets plus two recent, online, mixed-edit conditions per step."""

    def __init__(self, pairs, spans, seed, hard_window=128):
        self.pairs = {p['target_key']: p for p in pairs}
        if (len(self.pairs) != len(pairs) or len(pairs) < 8
                or self.pairs.keys() - spans.keys() or hard_window < 1):
            raise ValueError('Need at least eight unique aligned targets and a positive history window')
        self.spans = spans
        self.speakers = defaultdict(list)
        for key, pair in sorted(self.pairs.items()):
            self.speakers[pair['speaker']].append(key)
        self.rng = random.Random(seed_for('grid-word-local-conditions', seed))
        self.hard_window = hard_window
        self.hard = {'s1': {}, 's2': {}}
        self.fresh = deque()
        self.step = 0
        self.pending = None

    def _refill(self):
        # One randomized position in each of n equal bins for each speaker.
        # The resulting early/late prefixes preserve the pool's speaker proportions.
        entries = []
        for speaker in sorted(self.speakers):
            keys = self.speakers[speaker].copy()
            self.rng.shuffle(keys)
            entries.extend(((i + self.rng.random()) / len(keys), key) for i, key in enumerate(keys))
        self.fresh.extend(key for _, key in sorted(entries))

    def next_batch(self):
        if self.pending is not None:
            raise RuntimeError('Observe the current rollout before drawing another batch')
        self.step += 1
        used, deferred, batch = set(), [], []

        def take_fresh():
            while True:
                if not self.fresh:
                    self._refill()
                key = self.fresh.popleft()
                if key not in used:
                    return key
                deferred.append(key)

        for protocol in ('s1', 's2'):
            pool = self.hard[protocol]
            for stale in [k for k, (step, _) in pool.items() if self.step - step > self.hard_window]:
                del pool[stale]
            for slot in range(4):
                choices = [key for key in pool if key not in used] if slot == 3 else []
                if choices:
                    key = self.rng.choices(choices, weights=[pool[k][1] for k in choices], k=1)[0]
                    source = 'hard'
                else:
                    key = take_fresh()
                    source = 'new'
                used.add(key)
                pair = with_protocol(self.pairs[key], protocol)
                pair.update(word_spans=self.spans[key], sampling_source=source, focus_words_checked_on_real=[])
                batch.append(pair)
        self.fresh.extendleft(reversed(deferred))
        self.pending = [(pair['target_key'], pair['protocol']) for pair in batch]
        return batch

    def _update_hard(self, pools, step, groups):
        for group in groups:
            key = group['target_key']
            if key not in self.pairs:
                raise ValueError(f'Unknown training target: {key}')
            pool = pools[group['protocol']]
            edits = [candidate['edits'] for candidate in group['candidates']]
            if len(edits) < 2 or any(type(e) is not int or e < 0 for e in edits):
                raise ValueError(f'Invalid edit counts for {key}: {edits}')
            spread = max(edits) - min(edits)
            if spread:
                pool[key] = (step, spread)
            else:
                pool.pop(key, None)

    def observe(self, groups):
        """Keep mixed-edit conditions with priority proportional to their observed range."""
        actual = [(group['target_key'], group['protocol']) for group in groups]
        if actual != self.pending:
            raise ValueError(f'Rollout identities do not match the sampler at step {self.step}')
        self._update_hard(self.hard, self.step, groups)
        self.pending = None

    def reset_hard_history(self, step_groups):
        """Replace only the hard queue when a matched-prompt pilot switches to on-policy sampling."""
        if self.pending is not None:
            raise RuntimeError('Complete the current step before replacing hard history')
        history = list(deque(step_groups, maxlen=self.hard_window))
        expected = range(max(1, self.step - self.hard_window + 1), self.step + 1)
        if [step for step, _ in history] != list(expected):
            raise ValueError(f'Missing recent hard-condition history at step {self.step}')
        pools = {'s1': {}, 's2': {}}
        for step, groups in history:
            self._update_hard(pools, step, groups)
        self.hard = pools

    def replay(self, groups):
        """Restore RNG, permutations and hard pools from the completed-step JSONs in order."""
        self.next_batch()
        self.observe(groups)

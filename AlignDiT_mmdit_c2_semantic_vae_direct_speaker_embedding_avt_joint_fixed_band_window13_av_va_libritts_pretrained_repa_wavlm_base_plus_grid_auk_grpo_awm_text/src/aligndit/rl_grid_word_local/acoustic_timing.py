"""Transfer GRID training word boundaries to a generated waveform by acoustic DTW."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf


RATE = 16000
HOP = 160
WINDOW = 400
FFT = 512
BAND = 18  # 180 ms about the duration-normalized diagonal
GLOBAL_SIMILARITY = 0.58
SLOT_SIMILARITY = 0.62
SLOT_MARGIN = 0.12


@lru_cache(maxsize=1)
def _mel_filters():
    frequencies = np.fft.rfftfreq(FFT, 1 / RATE)
    mel_limits = 2595 * np.log10(1 + np.array([80, 7600]) / 700)
    edges = 700 * (10 ** (np.linspace(*mel_limits, 34) / 2595) - 1)
    up = (frequencies[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - frequencies[:, None]) / (edges[2:] - edges[1:-1])
    filters = np.maximum(np.minimum(up, down), 0)
    return (filters / filters.sum(axis=0)).astype(np.float32)


def _features(wave):
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Expected finite 16 kHz mono audio")
    if len(wave) < WINDOW or np.max(np.abs(wave)) < 1e-4:
        return None
    padded = np.pad(wave, (WINDOW // 2, WINDOW // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    power = abs(np.fft.rfft(frames * np.hanning(WINDOW), n=FFT)) ** 2
    mel = np.einsum("bf,fm->bm", power.astype(np.float32), _mel_filters(), optimize=False)
    total = mel.sum(axis=1)
    peak = max(float(np.percentile(total, 98)), 1e-8)
    voiced = total > peak * 0.001
    if voiced.sum() < 15:
        return None
    logmel = np.log(np.maximum(mel, peak * 1e-7))
    spectral = (logmel - logmel[voiced].mean(0)) / np.maximum(logmel[voiced].std(0), 0.75)
    spectral -= spectral.mean(1, keepdims=True)
    # Spectral shape is gain-invariant. Its change over 40 ms helps disambiguate
    # long steady vowels and repetitive low-energy regions.
    delta = np.roll(spectral, -2, 0) - np.roll(spectral, 2, 0)
    delta[:2] = 0
    delta[-2:] = 0
    vector = np.concatenate([spectral, 0.30 * delta], axis=1)
    vector /= np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-6)
    return vector, voiced


def _time_map(similarity, ref_voiced, gen_voiced):
    n, m = similarity.shape
    cost = 1 - similarity
    cost[~ref_voiced[:, None] & ~gen_voiced[None, :]] = 0.12
    cost[ref_voiced[:, None] ^ gen_voiced[None, :]] = 1.3
    distance = np.full((n + 1, m + 1), np.inf)
    move = np.zeros((n, m), dtype=np.int8)
    distance[0, 0] = 0
    for i in range(n):
        center = round(i * (m - 1) / (n - 1))
        for j in range(max(0, center - BAND), min(m, center + BAND + 1)):
            diagonal = distance[i, j]
            vertical = distance[i, j + 1] + 0.12
            horizontal = distance[i + 1, j] + 0.12
            if diagonal <= vertical and diagonal <= horizontal:
                best = diagonal
            elif vertical <= horizontal:
                best = vertical
                move[i, j] = 1
            else:
                best = horizontal
                move[i, j] = 2
            distance[i + 1, j + 1] = cost[i, j] + best
    i, j = n - 1, m - 1
    head = np.full(n, m, dtype=int)
    tail = np.zeros(n, dtype=int)
    while i >= 0 and j >= 0:
        head[i] = min(head[i], j)
        tail[i] = max(tail[i], j)
        direction = move[i, j]
        if direction != 2:
            i -= 1
        if direction != 1:
            j -= 1
    return (head + tail) * 0.5


@lru_cache(maxsize=64)
def _training_reference(data_root, target_key):
    parts = target_key.split("/")
    if (len(parts) != 3 or parts[0] != "grid" or not parts[1].startswith("s")
            or not parts[1][1:].isdigit() or not parts[2].isascii() or not parts[2].isalnum()):
        raise ValueError(f"Invalid GRID training identity: {target_key}")
    cache = Path(data_root) / "GRID_svae1000k_sample_seed666_fp32"
    wave, rate = sf.read(cache / "audio" / "train" / parts[1] / (parts[2] + ".wav"), dtype="float32")
    if rate != RATE:
        raise ValueError("Expected canonical 16 kHz GRID reference")
    return _features(wave)


def measure_acoustic_word_times(data_root, target_key, generated_wave, word_spans):
    """Return six training-only (start, end) intervals in seconds, or None per slot."""
    if len(word_spans) != 6:
        raise ValueError("Expected six GRID target word spans in 40 Hz frames")
    if hasattr(generated_wave, "detach"):
        generated_wave = generated_wave.detach().float().cpu().numpy()
    reference = _training_reference(str(data_root), target_key)
    generated = _features(generated_wave)
    unavailable = [None] * 6
    if reference is None or generated is None:
        return unavailable
    ref, ref_voiced = reference
    gen, gen_voiced = generated
    if not 0.85 <= len(gen) / len(ref) <= 1.15:
        return unavailable
    similarity = np.einsum("ib,jb->ij", ref, gen, optimize=False)
    mapping = _time_map(similarity, ref_voiced, gen_voiced)
    nearest = np.rint(mapping).astype(int)
    clock = np.arange(len(ref))
    score = similarity[clock, nearest]
    voiced = ref_voiced & gen_voiced[nearest]
    if voiced.sum() < 0.7 * ref_voiced.sum() or np.median(score[voiced]) < GLOBAL_SIMILARITY:
        return unavailable
    result = []
    for left, right in word_spans:
        # Reference frames are 25 ms, acoustic feature frames are 10 ms.
        a, b = left * 2.5, right * 2.5
        indices = clock[(clock >= a) & (clock < b) & voiced]
        start, end = np.interp([a, b], clock, mapping) * (HOP / RATE)
        ratio = (end - start) / ((right - left) / 40)
        if len(indices) < max(4, (b - a) * 0.35) or not 0.60 <= ratio <= 1.65:
            result.append(None)
            continue
        # Each accepted slot must fit its mapped speech better than alternative
        # speech times elsewhere in the same waveform.
        alternatives = gen_voiced & ((np.arange(len(gen)) < a - BAND) | (np.arange(len(gen)) > b + BAND))
        if alternatives.sum() < 10:
            result.append(None)
            continue
        competing = np.percentile(similarity[indices][:, alternatives], 85, axis=1)
        valid = np.median(score[indices]) >= SLOT_SIMILARITY and np.median(score[indices] - competing) >= SLOT_MARGIN
        result.append([float(start), float(end)] if valid else None)
    return result

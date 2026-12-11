"""Overlap a group's next Euler microbatch with scoring its previous waveforms."""

from concurrent.futures import ThreadPoolExecutor


def collect_candidates(chunks, score):
    """Keep one scoring request in flight and preserve candidate order across microbatches."""
    endpoints, scores = [], []
    pending = None

    def score_batch(waves):
        return [score(wave) for wave in waves]

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="grid-rewards") as executor:
        for endpoint, waves in chunks:
            endpoints.append(endpoint)
            if pending is not None:
                scores.extend(pending.result())
            pending = executor.submit(score_batch, waves)
        if pending is not None:
            scores.extend(pending.result())
    return endpoints, scores

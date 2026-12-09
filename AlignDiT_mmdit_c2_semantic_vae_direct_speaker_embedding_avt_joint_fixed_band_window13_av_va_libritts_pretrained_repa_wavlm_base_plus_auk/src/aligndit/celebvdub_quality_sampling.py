"""Choose distinct acoustic references for a full-coverage CelebV-Dub training epoch."""

from bisect import bisect_left
from collections import Counter
from itertools import accumulate, combinations
import math
import random


DUAL_THRESHOLD = 0.70
MAX_SCORE_GAP = 0.03


def _score(edge):
    return min(edge[1], edge[2])


def _rotating_index(edges, epoch_number):
    """The ordered choices must be sorted by decreasing weaker-encoder cosine."""
    best = _score(edges[0])
    floor = best - MAX_SCORE_GAP
    if best >= DUAL_THRESHOLD:
        floor = max(floor, DUAL_THRESHOLD)
    count = next((k for k, edge in enumerate(edges) if _score(edge) < floor), len(edges))
    return epoch_number % count


def _duration_matched_indices(candidates, count, budget):
    """Select a fixed count from duration-sorted candidates and refine the total by swaps."""
    durations = [row[0] for row in candidates]
    sums = list(accumulate(durations, initial=0.0))
    if budget <= sums[count]:
        return list(range(count))
    if budget >= math.fsum(durations[-count:]):
        return list(range(len(candidates) - count, len(candidates)))
    # Fixed-width window sums are nondecreasing. Find the closest window to
    # the budget even when the requested total is close to the feasible floor.
    first, last = 0, len(candidates) - count
    while first < last:
        middle = (first + last) // 2
        if sums[middle + count] - sums[middle] < budget:
            first = middle + 1
        else:
            last = middle
    start = min((max(0, first - 1), first),
                key=lambda i: abs(sums[i + count] - sums[i] - budget))
    selected = set(range(start, start + count))
    residual = budget - math.fsum(durations[k] for k in selected)
    while abs(residual) > 1e-4 and len(selected) < len(candidates):
        available = [k for k in range(len(durations)) if k not in selected]
        lengths = [durations[k] for k in available]
        best_error, swap = abs(residual), None
        for k in sorted(selected):
            desired = durations[k] + residual
            pos = bisect_left(lengths, desired)
            for p in (pos - 1, pos):
                if 0 <= p < len(lengths) and abs(lengths[p] - desired) < best_error - 1e-8:
                    best_error, swap = abs(lengths[p] - desired), (k, available[p])
        if swap is None:
            break
        old, new = swap
        selected.remove(old)
        selected.add(new)
        residual -= durations[new] - durations[old]
    # A one-swap local optimum can miss an exact two-swap combination on
    # small inventories with sparse clip durations. Enumerate when inexpensive.
    if abs(residual) > 1e-4 and len(candidates) <= 32 and math.comb(len(candidates), count) <= 100_000:
        return list(min(combinations(range(len(candidates)), count),
                        key=lambda c: abs(math.fsum(durations[k] for k in c) - budget)))
    return sorted(selected)


def select_quality_epoch(targets, refs, seconds, seed, epoch_number, *, row_count=None):
    """Return (target index, reference edge) entries without changing the input pool.

    Every covered target appears once. Extra rows use additional references that
    pass both voice cutoffs. Minimize the per-target repeat cap subject to the
    desired count and range of attainable total duration. If the desired hours
    are outside the range even with all eligible pairs, choose its nearest end.
    """
    if epoch_number < 0:
        raise ValueError("Epoch number must be nonnegative")
    targets = sorted(targets)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Expected distinct covered target indices")
    extra_count = (len(seconds) if row_count is None else row_count) - len(targets)
    if extra_count < 0:
        raise ValueError("Requested epoch size is smaller than its number of covered targets")
    static_rng = random.Random(seed)
    tie = [static_rng.random() for _ in seconds]
    rng = random.Random(f"{seed}:{epoch_number}")

    def rank(edge):
        j = edge[0]
        return (-_score(edge), not 2.0 <= seconds[j] <= 10.0, tie[j], j)

    epoch, spare = [], {}
    for i in targets:
        choices = sorted(refs[i], key=rank)
        if not choices:
            raise ValueError(f"Target {i} has no reference")
        primary = choices.pop(_rotating_index(choices, epoch_number))
        epoch.append((i, primary))
        strong = [edge for edge in choices if _score(edge) >= DUAL_THRESHOLD]
        if strong:
            spare[i] = strong
    if extra_count:
        if sum(map(len, spare.values())) < extra_count:
            raise ValueError("Too few unused dual-0.70 references to fill the requested baseline epoch")
        covered = set(targets)
        budget = math.fsum(s for i, s in enumerate(seconds) if i not in covered)
        ordered = sorted((seconds[i], rng.random(), i) for i in spare)
        max_cap = max(map(len, spare.values()))

        def candidates_at_cap(cap):
            return [row for row in ordered for _ in range(min(cap, len(spare[row[2]])))]

        def fits(candidates):
            return (len(candidates) >= extra_count
                    and math.fsum(r[0] for r in candidates[:extra_count]) <= budget + 1e-6
                    and math.fsum(r[0] for r in candidates[-extra_count:]) >= budget - 1e-6)

        candidates = candidates_at_cap(1)
        if not fits(candidates) and max_cap > 1:
            # Additional exposure per target is necessary for the count or duration budget.
            lo, hi = 2, max_cap
            while lo < hi:
                mid = (lo + hi) // 2
                if fits(candidates_at_cap(mid)):
                    hi = mid
                else:
                    lo = mid + 1
            candidates = candidates_at_cap(lo)
        selected = _duration_matched_indices(candidates, extra_count, budget)
        repeats = Counter(candidates[k][2] for k in selected)
        for i, n in repeats.items():
            for _ in range(n):
                edge = spare[i].pop(_rotating_index(spare[i], epoch_number))
                epoch.append((i, edge))
    rng.shuffle(epoch)
    return epoch

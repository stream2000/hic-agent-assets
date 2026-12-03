"""Corner products shared by the saddle, split-half recipe and host-side comparisons."""
import math

GENOME_SUMS = tuple(f'{corner}_{field}_genome' for corner in ('aa', 'bb', 'ab') for field in ('sum', 'count'))


def corner_product(sums):
    """AA·BB/AB² and its AA/AB and BB/AB factors, from six corner sums and counts."""
    aa, na, bb, nb, ab, nc = sums
    if not (ab and nc):
        return math.nan, math.nan, math.nan
    cross = ab / nc
    a = (aa / na) / cross if na else math.nan
    b = (bb / nb) / cross if nb else math.nan
    return a * b, a, b


def heldout_strength(sums):
    """Mean of the finite corner products of the two complementary held-out directions."""
    half = len(GENOME_SUMS)
    directions = [corner_product(sums[:half])[0], corner_product(sums[half:])[0]]
    finite = [v for v in directions if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else math.nan


def interval_holds_one(low, high):
    """Whether the held-out interval includes 1, or None if its bounds are unavailable."""
    if any(x is None or not math.isfinite(x) for x in (low, high)):
        return None
    return low <= 1 <= high

"""Block intervals of counts and shares, and BH q, for the columns the readings print beside a value.

Items on one chromosome are not independent units (neighbouring boundaries, bin pairs, sites share a domain, an
anchor, a fit), so the interval of a share comes from the blocks: in each of DRAWS draws as many blocks as there are
are drawn with replacement, every item of a drawn block enters with its multiplicity, the statistic is recomputed, and
the percentile 95 % interval is read (the cluster bootstrap of Davison & Hinkley 1997 §3.8, the ENCODE Genome Structure
Correction kind, Bickel et al. 2010). Fewer than FEWEST blocks holding items give no interval. The draws are seeded
(SEED, Python's random.Random), so the same items give the same interval on every run.

Plain Python: the statistics are sums over a few dozen blocks. The runtime computed these numbers when it printed a
result until 2026-12; the functions are the same, so the columns hold the numbers it printed."""
import random

DRAWS = 1000
SEED = 0
TAIL = 0.025
FEWEST = 3

_WEIGHTS = {}


def weights(n):
    """DRAWS lists of n multiplicities: n blocks drawn with replacement from n, seeded, the same on every run."""
    if n not in _WEIGHTS:
        rng = random.Random(SEED)
        out = []
        for _ in range(DRAWS):
            w = [0] * n
            for _ in range(n):
                w[rng.randrange(n)] += 1
            out.append(w)
        _WEIGHTS[n] = out
    return _WEIGHTS[n]


def quantile(values, q):
    """The q quantile of values, linear between order statistics (numpy's default)."""
    v = sorted(values)
    if not v:
        return None
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _interval(stats):
    stats = [s for s in stats if s is not None]
    if not stats:
        return None
    return quantile(stats, TAIL), quantile(stats, 1 - TAIL)


def held(blocks):
    """The blocks that hold items: names with a non-zero count."""
    return [b for b, (x, y) in blocks.items() if x or y]


def share_interval(blocks):
    """(low, high, n blocks) of the share a / (a + b) over the block draws; blocks = {block: (a, b)}. None with fewer
    than FEWEST blocks holding a or b."""
    names = sorted(held(blocks))
    if len(names) < FEWEST:
        return None
    a = [blocks[b][0] for b in names]
    t = [blocks[b][0] + blocks[b][1] for b in names]
    stats = []
    for w in weights(len(names)):
        n = sum(wi * ti for wi, ti in zip(w, t))
        stats.append(sum(wi * ai for wi, ai in zip(w, a)) / n if n else None)
    lo, hi = _interval(stats)
    return lo, hi, len(names)


def draws(counts, names):
    """[(count, total)] per draw of the items of `counts` ({block: (count, total)}) over the blocks `names`."""
    k = [counts.get(b, (0, 0))[0] for b in names]
    n = [counts.get(b, (0, 0))[1] for b in names]
    return [(sum(wi * v for wi, v in zip(w, k)), sum(wi * v for wi, v in zip(w, n))) for w in weights(len(names))]


def difference_interval(x, y, names=None):
    """(low, high, n blocks) of share x minus share y; x, y = {block: (count, total)}. The blocks (`names`, default
    the blocks holding items of either) are drawn once for both: a drawn block brings the items of both sets on it.
    None with fewer than FEWEST blocks holding items of either set."""
    if len(set(held(x)) | set(held(y))) < FEWEST:
        return None
    names = sorted(names if names is not None else set(held(x)) | set(held(y)))
    found = _interval([(a / b - c / d) if b and d else None for (a, b), (c, d) in zip(draws(x, names), draws(y, names))])
    if found is None:
        return None
    return found[0], found[1], len(set(held(x)) | set(held(y)))


def count_blocks(blocks, a, b=None):
    """{block: [x, y]} of items: `blocks` the block of each item, `a` whether it counts for x, `b` whether for y
    (counts) or None (shares: y counts every item). Blocks as strings, as the item tables hold them."""
    out = {}
    for i, blk in enumerate(blocks):
        x, y = bool(a[i]), (bool(b[i]) if b is not None else True)
        if b is not None and not (x or y):
            continue
        c = out.setdefault(str(blk), [0, 0])
        c[0] += x
        c[1] += y
    return out


def share_columns(name, a, b, blocks):
    """{<name>, <name>_block_low, <name>_block_high, <name>_blocks}: the share a / (a + b) of two counts and its block
    interval (`blocks` = {block: (a, b)}); the interval empty with fewer than FEWEST blocks."""
    total = a + b
    out = {name: a / total if total else float('nan'), f'{name}_block_low': float('nan'),
           f'{name}_block_high': float('nan'), f'{name}_blocks': len(held(blocks))}
    got = share_interval(blocks)
    if got is not None:
        out[f'{name}_block_low'], out[f'{name}_block_high'] = got[0], got[1]
    return out


def difference_columns(x, y, universe, name='share_difference'):
    """{<name>, <name>_block_low, <name>_block_high, <name>_blocks}: share x minus share y (x, y = {block: (count,
    total)}) and its block interval, the blocks `universe` drawn once for both (every block of the items the reading
    compares, so pairs of sets are drawn alike); the interval empty with fewer than FEWEST blocks holding items."""
    tx, ty = sum(v[1] for v in x.values()), sum(v[1] for v in y.values())
    out = {name: (sum(v[0] for v in x.values()) / tx - sum(v[0] for v in y.values()) / ty) if tx and ty
           else float('nan'), f'{name}_block_low': float('nan'), f'{name}_block_high': float('nan'),
           f'{name}_blocks': len(set(held(x)) | set(held(y)))}
    got = difference_interval(x, y, universe)
    if got is not None:
        out[f'{name}_block_low'], out[f'{name}_block_high'] = got[0], got[1]
    return out


def bh_q(ps):
    """Benjamini-Hochberg q of each p (Benjamini & Hochberg 1995, J R Stat Soc B 57:289-300), None where p is None:
    the step-up adjusted p over the p values given."""
    given = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    q, low = [None] * len(ps), 1.0
    for rank in range(len(given), 0, -1):
        p, i = given[rank - 1]
        low = min(low, p * len(given) / rank)
        q[i] = min(1.0, low)
    return q

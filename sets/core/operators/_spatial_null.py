"""Spatial nulls for interval and track association (stage 3, step 1; DESIGN §2.2d): random placements of a set of
positions along the genome that keep what makes genomic positions non-random.

Plain Python with numpy, and no `hicagent` import (the same rule and import check as `rules/`). Nothing calls it yet.

Regions are a dict `{chromosome: array of shape (n, 2)}` of half-open [start, end) intervals, in bp. A point or a bin is
an interval of its own width. A `statistic` is a function of such a dict that returns one number (an overlap count, the
mean of a track at the regions, ...): the null re-evaluates it on every random placement, so the observed value and the
null come from the same function. If the statistic also reads a second, fixed set or a track, the caller restricts that
to the same universe (`restrict_to_universe`), as the observed regions are here (stage-3 DESIGN property P6).

Two nulls:
  circular_shift      each chromosome's set is rotated by one uniform random offset, wrapping at the chromosome end. Spacing,
                      widths and set size are kept exactly. An interval that crosses the end is kept whole, so its end can
                      pass the chromosome length; it is not split.
  shuffle_in_universe every region is re-placed uniformly at random on its own chromosome, keeping its width, entirely
                      inside one measurable (evaluable) interval (bedtools shuffle -chrom -excl; GAT).

Both return the p = (1 + b) / (1 + B) of the one-sided count of draws at least as extreme (never 0; floor 1 / (B + 1);
the default alternative is 'greater': an association above chance), the p of each side (`p_greater`, `p_less`, both always
given since S3-8), the fold of the observed value over the mean of the null, and the null's 2.5-97.5 % range (DESIGN §2.2d)."""
import numpy as np

B_DEFAULT = 1000
_ALTERNATIVES = ('greater', 'less', 'two-sided')


def _regions(regions):
    out = {}
    for chrom, arr in regions.items():
        a = np.asarray(arr, dtype=np.int64).reshape(-1, 2)
        if a.size and (a[:, 1] <= a[:, 0]).any():
            raise ValueError(f'{chrom}: an interval with end <= start')
        out[chrom] = a
    return out


def restrict_to_universe(regions, universe):
    """The regions that lie entirely inside one interval of `universe` (a dict of (n, 2) arrays, merged and sorted here),
    and how many were dropped: (restricted regions, n_dropped). A region on a chromosome the universe lacks is dropped."""
    out, dropped = {}, 0
    for chrom, a in _regions(regions).items():
        uni = _merge(np.asarray(universe.get(chrom, np.empty((0, 2))), dtype=np.int64).reshape(-1, 2))
        if a.shape[0] == 0 or uni.shape[0] == 0:
            dropped += a.shape[0]
            out[chrom] = a[:0]
            continue
        i = np.searchsorted(uni[:, 0], a[:, 0], side='right') - 1
        inside = (i >= 0) & (a[:, 1] <= uni[np.maximum(i, 0), 1])
        dropped += int((~inside).sum())
        out[chrom] = a[inside]
    return out, dropped


def _merge(iv):
    """Sorted, with overlapping and touching intervals merged."""
    if iv.shape[0] == 0:
        return iv
    iv = iv[np.argsort(iv[:, 0], kind='stable')]
    ends = np.maximum.accumulate(iv[:, 1])
    first = np.flatnonzero(np.concatenate([[True], iv[1:, 0] > ends[:-1]]))
    last = np.append(first[1:] - 1, iv.shape[0] - 1)
    return np.stack([iv[first, 0], ends[last]], axis=1)


def _result(method, observed, null, *, alternative, B, seed, n_regions, extra):
    if alternative not in _ALTERNATIVES:
        raise ValueError(f'alternative must be one of {_ALTERNATIVES}')
    null = np.asarray(null, dtype=float)
    tol = 1e-9 * max(float(np.abs(null).max()) if null.size else 0.0, abs(observed), 1e-300)
    ge = int((null >= observed - tol).sum())
    le = int((null <= observed + tol).sum())
    p_ge, p_le = (1 + ge) / (1 + B), (1 + le) / (1 + B)
    p = {'greater': p_ge, 'less': p_le, 'two-sided': min(1.0, 2.0 * min(p_ge, p_le))}[alternative]
    mean = float(null.mean())
    sd = float(null.std(ddof=1)) if B > 1 else None
    fold = observed / mean if mean != 0 else None
    low, high = (float(x) for x in np.quantile(null, [0.025, 0.975]))
    res = {'method': method, 'statistic': float(observed), 'statistic_name': 'observed value of the statistic',
           'p': float(p), 'p_greater': float(p_ge), 'p_less': float(p_le), 'p_floor': (1.0 if alternative != 'two-sided' else 2.0) / (1 + B), 'alternative': alternative,
           'n_draws_at_least_as_extreme': ge if alternative == 'greater' else le if alternative == 'less' else min(ge, le),
           'B': int(B), 'seed': int(seed), 'null_mean': mean, 'null_sd': sd, 'null_low': low, 'null_high': high,
           'null_interval': '2.5-97.5 %', 'fold': fold, 'log2_fold': float(np.log2(fold)) if fold and fold > 0 else None,
           'z': None if not sd else float((observed - mean) / sd), 'effect': fold, 'effect_kind': 'fold',
           'unit': 'random placements', 'n': {'regions': int(n_regions)}}
    res.update(extra)
    return res


def circular_shift(regions, chrom_sizes, statistic, *, B=B_DEFAULT, seed=0, alternative='greater'):
    """The circular-shift null (regioneR `circularRandomizeRegions`, Gel et al. 2016): in each of B draws every
    chromosome's regions are moved by one uniform random offset in [0, chromosome length), wrapping at the end. Keeps the
    spacing, the widths and the set size on each chromosome exactly. `chrom_sizes` maps a chromosome to its length in bp
    (every chromosome of `regions` needs one). Returns p = (1 + b) / (1 + B) and the fold over the null mean (see the
    module docstring)."""
    reg = _regions(regions)
    for chrom, a in reg.items():
        if chrom not in chrom_sizes:
            raise ValueError(f'{chrom}: no chromosome size')
        if a.size and a[:, 1].max() > chrom_sizes[chrom]:
            raise ValueError(f'{chrom}: a region ends after the chromosome length {chrom_sizes[chrom]}')
    rng = np.random.default_rng(seed)
    observed = statistic(reg)
    null = np.empty(B)
    for b in range(B):
        shifted = {}
        for chrom, a in reg.items():
            length = int(chrom_sizes[chrom])
            offset = int(rng.integers(0, length))
            width = a[:, 1] - a[:, 0]
            start = (a[:, 0] + offset) % length
            shifted[chrom] = np.stack([start, start + width], axis=1)
        null[b] = statistic(shifted)
    return _result('circular_shift', observed, null, alternative=alternative, B=B, seed=seed,
                   n_regions=sum(a.shape[0] for a in reg.values()), extra={'n_dropped_outside_universe': 0})


def shuffle_in_universe(regions, universe, statistic, *, B=B_DEFAULT, seed=0, alternative='greater'):
    """The length-matched shuffle null inside the evaluable universe (bedtools shuffle -chrom -excl, Quinlan & Hall 2010;
    GAT, Heger et al. 2013): in each of B draws every region is re-placed on its own chromosome, keeping its width, with a
    start drawn uniformly over all positions at which it lies entirely inside one interval of `universe` (a dict of
    (n, 2) arrays: the bins or positions that can be measured in every sample used).

    The observed regions are first restricted to the universe (a region not entirely inside it is dropped, and
    `n_dropped_outside_universe` says how many), so adding positions outside the universe to the set changes neither the
    observed value nor the null. Every kept region fits at least where it
    stands, so each can be placed. Returns p = (1 + b) / (1 + B) and the fold over the null mean."""
    reg, dropped = restrict_to_universe(regions, universe)
    uni = {c: _merge(np.asarray(universe[c], dtype=np.int64).reshape(-1, 2)) for c in reg if c in universe}
    plans = {}                                  # chromosome -> [(row indices, width, interval starts, cumulative counts)]
    for chrom, a in reg.items():
        if a.shape[0] == 0:
            continue
        width = a[:, 1] - a[:, 0]
        groups = []
        for w in np.unique(width):
            rows = np.flatnonzero(width == w)
            room = (uni[chrom][:, 1] - uni[chrom][:, 0]) - w + 1          # valid starts per interval
            room = np.maximum(room, 0)
            groups.append((rows, int(w), uni[chrom][:, 0], np.cumsum(room), room))
        plans[chrom] = groups
    rng = np.random.default_rng(seed)
    observed = statistic(reg)
    null = np.empty(B)
    for b in range(B):
        placed = {}
        for chrom, a in reg.items():
            out = np.empty_like(a)
            for rows, w, starts, cum, room in plans.get(chrom, ()):
                draw = rng.integers(0, int(cum[-1]), size=rows.size)
                j = np.searchsorted(cum, draw, side='right')
                before = np.where(j > 0, cum[np.maximum(j - 1, 0)], 0)
                pos = starts[j] + (draw - before)
                out[rows, 0], out[rows, 1] = pos, pos + w
            placed[chrom] = out
        null[b] = statistic(placed)
    return _result('shuffle_in_universe', observed, null, alternative=alternative, B=B, seed=seed,
                   n_regions=sum(a.shape[0] for a in reg.values()), extra={'n_dropped_outside_universe': int(dropped)})

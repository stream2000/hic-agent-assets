"""The second diagonal read as a local peak of P(s) itself (4b lane DECAY): the reading Gibcus et al. 2018 took.

The paper tracks the second diagonal as "a local peak at ~3 Mb" of P(s) at 15 min, moving to "~12 Mb" at 60 min (main text, quoted
in stage4b/decay-work/QUOTES.md), with P(s) from raw counts over possible pairs in exponentially spaced distance bins (ratio 1.12;
that sentence is in the registered reference and in decay_curve's `says:`, the Methods supplement itself could not be fetched in 4b:
the ratio is a parameter whose source says so). The derivative peak of the same measure is another reading (the loop-size reading
of Gassler 2017), not this one.

What this module is, and is not:

- `binned_ps`: P(s) in geometric distance bins of ratio `ratio`, pooled over the chromosomes in the view: the sum of the balanced
  (or raw) contacts over the sum of the valid (or possible) pairs of every diagonal in the bin. No smoothing: the paper's curve is not
  smoothed, and the reliability rule below is what keeps its scatter out of the answer.
- `ps_maxima`: every strict interior local maximum of log10 P(s), with the reliability rule of derivative_maxima (prominence over the
  noise, factor 3), applied to P(s): the prominence is on log10 P(s); the noise is the scatter of log P(s) beside the maximum (local_noise: third
  differences on the flanks, in standard-deviation units, not its curvature and not the peak itself), local because the scatter grows
  with distance (fewer pairs per bin). The selected peak is the most prominent RELIABLE
  maximum; no reliable maximum gives no peak and the reason in words, never an unreliable bump presented as the second diagonal.
- A pooled P(s) steps where a chromosome ends (the last diagonals of a region are edge pairs): `step_share`, the share of the valid pairs
  at the start of a bin's neighbourhood that belongs to regions with no valid pair at its end. A maximum on a step of 1 % or more is
  never reliable (a stated library choice; on a time course of 21 maps one step, at 61 Mb, was the highest reliable maximum of 12 curves before this rule).
"""
import numpy as np
import pandas as pd

from ._common import short_of
from .derivative_maxima import MIN_POINTS, RELIABILITY_FACTOR, maxima_table
from .loop_size_from_decay import vertex

RATIO = 1.12             # Gibcus 2018 (see the module docstring for what could and could not be read)
MIN_NVALID = 200         # cooltools 0.7.0 logbin_expected min_nvalid default: a bin with fewer valid pairs is not reported
NOISE_WINDOW = 15        # bins on each side of a maximum for its local noise: a stated library choice (0.75 decade at ratio 1.12)
CORE = 5                 # bins around a maximum left out of its noise (a stated library choice: a peak is not its own scatter)
FLANK_MIN = 4            # third differences needed on the flanks
STEP_SHARE = 0.01        # a chromosome step: regions that stop contributing within three bins hold this share of the valid pairs (a stated library choice)
NO_PEAK = 'no reliable P(s) peak at this depth'      # what the card says of a sample whose P(s) has no reliable local maximum
COLUMNS = ['dist_bin_id', 'distance_bp', 'low_bp', 'high_bp', 'n_valid', 'ps', 'step_share']
PEAK_COLUMNS = ['peak_bp', 'peak_ps', 'search_low_bp', 'search_high_bp', 'n_points', 'not_evaluable', 'n', 'min_n']


def edges(first, last, ratio):
    """Integer diagonal edges (in bins) growing by `ratio`, from `first` to past `last`: [e_i, e_i+1) is one distance bin. At short
    distances the ratio is less than one diagonal and the bins are single diagonals."""
    if ratio <= 1:
        raise ValueError('ps_bin_ratio must be above 1')
    out, k = [], 0
    while True:
        e = int(np.floor(first * ratio ** k))
        if not out or e > out[-1]:
            out.append(e)
        if e > last:
            return np.asarray(out)
        k += 1


def binned_ps(expected, binsize, ignore_diags, ratio=RATIO, counts='balanced', min_nvalid=MIN_NVALID):
    """P(s) in geometric bins from a cooltools `expected_cis` table (cis, one row per region and diagonal). `counts` is the column
    summed over the numerator: 'balanced' (balanced.sum over the valid pairs) or 'raw' (count.sum over the possible pairs: the
    table must come from expected_cis with clr_weight_name=None, where every bin pair is valid)."""
    column = 'balanced.sum' if counts == 'balanced' else 'count.sum'
    table = expected.loc[expected.region1.eq(expected.region2) & expected.dist.ge(max(int(ignore_diags), 1))
                         & expected[column].notna() & expected.n_valid.gt(0)]
    if table.empty:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in COLUMNS})
    per_diag = table.groupby('dist').agg(total=(column, 'sum'), n_valid=('n_valid', 'sum')).reset_index()
    bounds = edges(int(per_diag.dist.min()), int(per_diag.dist.max()), ratio)
    per_diag['bin'] = np.searchsorted(bounds, per_diag.dist.to_numpy(), side='right') - 1
    by_region = table.groupby(['dist', 'region1']).n_valid.sum().unstack(fill_value=0)      # valid pairs of each region at each diagonal
    first = per_diag.groupby('bin').dist.min()
    last = per_diag.groupby('bin').dist.max()
    ids = list(first.index)
    rows = []
    for at, k in enumerate(ids):
        part = per_diag.loc[per_diag.bin.eq(k)]
        n = float(part.n_valid.sum())
        if n < min_nvalid:
            continue
        before, after = ids[max(at - 1, 0)], ids[min(at + 1, len(ids) - 1)]
        rows.append(dict(dist_bin_id=int(k), distance_bp=float((part.dist * part.n_valid).sum() / n * binsize),
                         low_bp=float(part.dist.min() * binsize), high_bp=float((part.dist.max() + 1) * binsize), n_valid=n,
                         ps=float(part.total.sum() / n), step_share=step_share(by_region, first[before], last[after])))
    return pd.DataFrame(rows, columns=COLUMNS)


def step_share(by_region, start_diag, end_diag):
    """The share of the valid pairs at diagonal `start_diag` that belongs to regions with no valid pair at `end_diag`: the regions
    (chromosomes) that stop contributing between the two. Pooled P(s) steps where a chromosome ends (its last diagonals are
    edge pairs of low and noisy contact), so a maximum on such a step is the composition of the pool, not a feature of the curve."""
    begin, end = by_region.loc[start_diag], by_region.loc[end_diag]
    total = float(begin.sum())
    return float(begin[(begin > 0) & (end == 0)].sum() / total) if total else 0.0


def local_noise(y, k, window=NOISE_WINDOW):
    """The scatter (a standard deviation) of log10 P(s) beside the maximum at bin k: the median absolute deviation of the third
    differences of the curve in the `window` bins on each side, leaving out the CORE bins around the maximum, scaled by
    1 / (0.6745 * sqrt(20)) (for white noise of standard deviation s the third differences have standard deviation s * sqrt(20)).
    The flanks, because a peak inflates every difference it covers (its own curvature is not scatter); the third differences,
    because a smooth, curved P(s) has almost none. Fewer than FLANK_MIN differences on the flanks (a maximum near an end of the
    range): the third differences of the whole range."""
    y = np.asarray(y, dtype=float)
    steps = [np.diff(part, n=3) for part in (y[max(0, k - window):max(0, k - CORE + 1)], y[k + CORE:k + window + 1]) if len(part) > 3]
    steps = np.concatenate(steps) if steps else np.array([])
    if len(steps) < FLANK_MIN:
        steps = np.diff(y, n=3)
    return float(np.median(np.abs(steps - np.median(steps))) / (0.6745 * np.sqrt(20))) if len(steps) else 0.0


def ps_maxima(curve, lo, hi, factor=RELIABILITY_FACTOR, window=NOISE_WINDOW, step=STEP_SHARE, select_peak=True):
    """(maxima table, n bins) of every strict interior local maximum of log10 P(s) for the bins of `curve` in [lo, hi]. `selected` marks
    the most prominent reliable maximum, none when no maximum is reliable. `peak_ps` is P(s) at the maximum's vertex (a parabola through
    the bin and its two neighbours in log10 distance). `step_share` is the curve's own column at the maximum's bin: a maximum whose
    share is `step` or more sits on a chromosome step of the pool and is never reliable."""
    inside = curve.loc[curve.distance_bp.between(lo, hi) & curve.ps.gt(0) & np.isfinite(curve.ps)].sort_values('distance_bp')
    inside = inside.reset_index(drop=True)
    shape = pd.DataFrame({'mid': inside.distance_bp, 'slope': np.log10(inside.ps)})
    share = inside.step_share.fillna(0).to_numpy() if 'step_share' in inside else np.zeros(len(inside))
    table = maxima_table(inside.distance_bp.to_numpy(), shape.slope.to_numpy(), lambda k: vertex(shape, k), factor,
                         select='reliable_only' if select_peak else 'none', noise_at=lambda y, k: local_noise(y, k, window), rank_by='prominence',
                         veto=share >= step)
    table['peak_slope'] = 10 ** table.peak_slope          # P(s) at the vertex, not its logarithm
    table = table.rename(columns={'peak_slope': 'peak_ps'})
    table['step_share'] = [float(share[int(np.flatnonzero(inside.distance_bp.to_numpy() == d)[0])]) for d in table.observed_bp]
    return table, len(inside)


def ps_peak(curve, lo, hi, factor=RELIABILITY_FACTOR, window=NOISE_WINDOW, step=STEP_SHARE):
    """(peaks row, maxima) for one sample: the selected second-diagonal peak of P(s) or, with no value, the reason in words."""
    maxima, n = ps_maxima(curve, lo, hi, factor, window, step)
    row = dict(peak_bp=np.nan, peak_ps=np.nan, search_low_bp=lo, search_high_bp=hi, n_points=n, not_evaluable='', n=n, min_n=MIN_POINTS)
    if short := short_of(n, MIN_POINTS, 'log bins', 'a local peak of P(s)'):
        return {**row, **short}, maxima
    chosen = maxima.loc[maxima.selected]
    if chosen.empty:
        why = (f'{NO_PEAK} (no interior local maximum of P(s) in the search range)' if maxima.empty else
               f'{NO_PEAK} ({len(maxima)} local maxim' + ('um' if len(maxima) == 1 else 'a') + f' of P(s) found, none with prominence at least {factor:g} times its local noise'
               + (f', {int(maxima.step_share.ge(step).sum())} of them on a chromosome step of the pool' if maxima.step_share.ge(step).any() else '') + ')')
        return {**row, 'not_evaluable': why}, maxima
    row.update(peak_bp=float(chosen.peak_bp.iloc[0]), peak_ps=float(chosen.peak_ps.iloc[0]))
    return row, maxima

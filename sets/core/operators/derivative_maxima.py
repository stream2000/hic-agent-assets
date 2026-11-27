"""The reliability rule of a peak read off a noisy derived curve, in one place (4b lane A, class "an extreme taken from a noisy
derived curve with no reliability fact"). Every operator that reports a peak or an extreme of a derivative (the P(s) log-log
slope: decay_derivative_peak, loop_size_from_decay) builds its `maxima` table here, so the rule is not written twice:

- the candidates are the strict interior local maxima of the curve inside the search range;
- `prominence`: scipy.signal.peak_prominences, how far a maximum stands above the higher of the two valleys that separate it
  from a higher point;
- `noise`: the median absolute deviation of the first differences of the curve over the same range, one number per sample (P(s)
  itself, whose scatter grows with distance: the scatter of log P(s) about its running median within a window around each maximum,
  ps_peak.local_noise, through `noise_at`);
- `reliable`: prominence >= factor x noise (factor = RELIABILITY_FACTOR, a stated library choice, never tuned to a number);
- `reliable_rank`: the reliable maxima counted from the shortest distance up (empty for the others);
- `selected`: the maximum the operator reports as its peak. It is selected THROUGH the reliability (`select`): the highest reliable
  maximum, or, when none is reliable, the highest one carrying reliable=False so the caller can flag it (4b DECAY, class "a selected
  or headline value ignores the reliability flag computed beside it"; the lint is tests/core/library/test_selected_through_reliability.py).
"""
import numpy as np
import pandas as pd
from scipy.signal import peak_prominences

from ._common import short_of

RELIABILITY_FACTOR = 3.0
MIN_POINTS = 3     # a strict interior maximum needs a point on each side: `min_n: {bins: 3}` in each operator's YAML
# The min-n class (_common.short_of / MIN_N_COLUMNS): a curve with fewer points than a peak needs writes its normal row with no value
# and these columns; the reason is in words in `not_evaluable`.
RELIABILITY_BASIS = ('A local maximum of the derivative is reliable when its prominence is at least this many times the noise of the '
                     'slope (the median absolute deviation of its first differences in the search range). A stated library choice '
                     'with scipy.signal.find_peaks prominence as the method (the derivative peaks of Gassler 2017 and Gibcus 2018 '
                     'come with no reliability rule): 3 is the usual multiple of a robust noise scale. It marks maxima in '
                     'maxima.tsv and moves no selected peak.')
MAXIMA_COLUMNS = ['peak_bp', 'peak_slope', 'observed_bp', 'prominence', 'noise', 'prominence_over_noise', 'reliable', 'reliable_rank', 'selected']
RELIABILITY_COLUMNS = ['prominence', 'noise', 'prominence_over_noise', 'reliable']   # beside the selected peak of a one-row table


def empty_maxima():
    return pd.DataFrame({'peak_bp': pd.Series(dtype=float), 'peak_slope': pd.Series(dtype=float), 'observed_bp': pd.Series(dtype=float),
                         'prominence': pd.Series(dtype=float), 'noise': pd.Series(dtype=float),
                         'prominence_over_noise': pd.Series(dtype=float), 'reliable': pd.Series(dtype=bool),
                         'reliable_rank': pd.Series(dtype='Int64'), 'selected': pd.Series(dtype=bool)})[MAXIMA_COLUMNS]


def interior_maxima(y):
    return np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])) + 1 if len(y) > 2 else np.array([], dtype=int)


def noise_of(y, order=1):
    """The median absolute deviation of the first differences of `y`: a robust scale of a slope's own scatter (the rule of the
    derivative maxima). One number per curve."""
    steps = np.diff(np.asarray(y, dtype=float), n=order)
    return float(np.median(np.abs(steps - np.median(steps)))) if len(steps) else 0.0


def maxima_table(distance_bp, slope, place, factor=RELIABILITY_FACTOR, select='highest', noise_at=None, rank_by='height', veto=None):
    """Every strict interior local maximum of `slope` (values at `distance_bp`, both inside the search range) with its prominence,
    the noise and `reliable`. `place(k)` gives (peak_bp, peak_slope) of the maximum at index k (the operator's own interpolation
    between bins). `select` says which maximum is `selected`:

    - 'highest': the highest maximum (the rule before 4b DECAY, kept as an option);
    - 'reliable': the highest reliable maximum when there is one, otherwise the highest maximum (it then carries reliable=False,
      which the caller shows on its card line: a selected peak never hides its reliability);
    - 'reliable_only': the highest reliable maximum, none when no maximum is reliable;
    - 'none': list maxima without selecting a peak.

    "Highest" is by `rank_by`: 'height' (the value of the curve at the maximum: the derivative peak) or 'prominence' (how far the
    maximum stands above its valley: a bump on a falling curve such as P(s) itself, whose highest point is always its start).

    A curve with no scatter at all (noise 0) has no ratio: prominence_over_noise is NaN (never inf, which would stop the summary step
    that reads it, a summary over all-infinite values fails) and the maximum is reliable when it has any prominence.

    `veto` (a boolean per point, optional): a maximum at a vetoed point is never reliable (a reason outside the curve's own
    scatter, stated by the caller and written in its own column: P(s) pooled over chromosomes steps where a chromosome ends).

    The noise is `noise_of(slope)`, one number per curve, unless `noise_at(slope, k)` gives the noise around the maximum at index k
    (a curve whose scatter grows with distance, P(s) itself: ps_peak.local_noise)."""
    y = np.asarray(slope, dtype=float)
    x = np.asarray(distance_bp, dtype=float)
    maxima = interior_maxima(y)
    if not len(maxima):
        return empty_maxima()
    whole = noise_of(y)
    prominence = peak_prominences(y, maxima)[0]
    rows = []
    for k, height in zip(maxima, prominence):
        noise = noise_at(y, int(k)) if noise_at else whole
        bp, top = place(int(k))
        rows.append(dict(peak_bp=bp, peak_slope=top, observed_bp=float(x[k]), prominence=float(height), noise=noise,
                         # library choice: no field source found for factor x local noise (RELIABILITY_FACTOR 3); prominence, noise and prominence_over_noise are printed; RULES R31 (owner, step 4) [A758]
                         prominence_over_noise=float(height / noise) if noise > 0 else np.nan, reliable=bool(height >= factor * noise) and not (veto is not None and veto[k]),
                         selected=False, height=float(y[k])))
    frame = pd.DataFrame(rows).sort_values('observed_bp', kind='stable').reset_index(drop=True)
    frame['reliable_rank'] = pd.array(frame.reliable.cumsum().where(frame.reliable), dtype='Int64')
    pool = frame.loc[frame.reliable] if select in ('reliable', 'reliable_only') and frame.reliable.any() else frame
    if select != 'none' and (select != 'reliable_only' or frame.reliable.any()):
        frame.loc[pool['prominence' if rank_by == 'prominence' else 'height'].idxmax(), 'selected'] = True
    return frame[MAXIMA_COLUMNS]


def reliability_of_selected(maxima):
    """{prominence, noise, prominence_over_noise, reliable} of the selected maximum, for the columns beside a one-row peak table
    (NaN and False when no maximum is selected)."""
    chosen = maxima.loc[maxima.selected]
    if chosen.empty:
        return dict(prominence=np.nan, noise=np.nan, prominence_over_noise=np.nan, reliable=False)
    row = chosen.iloc[0]
    return {name: row[name] for name in RELIABILITY_COLUMNS}


def too_few_points(n):
    return short_of(n, MIN_POINTS, 'log bins', 'a peak of the P(s) derivative')

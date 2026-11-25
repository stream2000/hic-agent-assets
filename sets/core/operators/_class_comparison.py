"""Two-sample rank-sum and descriptive statistics used by class and quantile comparisons."""
import re

import numpy as np
from scipy import stats

LOG_UNIT = re.compile(r'log|z-?score', re.I)
RATIO_KIND = 'median ratio to the reference median'
DIFFERENCE_KIND = 'median difference from the reference median, in the track units'


def signed_scale(unit, minimum, reference):
    """True when a ratio of a class median to the reference median is not a quantity on this track: the declared unit says it is a
    log or standardised score (the track's own declaration, never its name); or a measured value is below zero; or the reference
    median is not above zero (the ratio flips sign or is undefined). The shared rule of every reader of a median over a reference
    median: class_comparison, and through it signal_by_compartment and any measure reading its median_ratio."""
    if unit is not None and isinstance(unit, str) and LOG_UNIT.search(unit):
        return True
    if minimum is not None and np.isfinite(minimum) and minimum < 0:
        return True
    return bool(reference is not None and np.isfinite(reference) and reference <= 0)


def estimate_unit(signed, unit):
    """The unit of the estimate: "ratio" on a positive scale, else the declared unit of the track or "track units"."""
    if not signed:
        return 'ratio'
    return unit if isinstance(unit, str) and unit and unit.lower() not in ('nan', 'none') else 'track units'


def compare(a, b):
    """The statistics of two arrays of finite values."""
    row = dict(n_a=len(a), n_b=len(b), mean_a=np.nan, mean_b=np.nan, median_a=np.nan, median_b=np.nan,
               median_difference=np.nan, mean_difference=np.nan, U=np.nan, p=np.nan, auc=np.nan, not_evaluable='')
    if len(a):
        row.update(mean_a=float(a.mean()), median_a=float(np.median(a)))
    if len(b):
        row.update(mean_b=float(b.mean()), median_b=float(np.median(b)))
    if not len(a) or not len(b):
        row['not_evaluable'] = 'a class has no object with a value'
        return row
    u = stats.mannwhitneyu(a, b, alternative='two-sided')
    row.update(median_difference=row['median_a'] - row['median_b'], mean_difference=row['mean_a'] - row['mean_b'],
               U=float(u.statistic), p=float(u.pvalue), auc=float(u.statistic) / (len(a) * len(b)))
    return row

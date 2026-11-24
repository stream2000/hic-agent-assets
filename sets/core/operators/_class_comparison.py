"""Two-sample rank-sum and descriptive statistics used by class and quantile comparisons."""
import numpy as np
from scipy import stats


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

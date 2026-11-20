"""Two classes of objects compared on one per-object value: per class n, mean and median, and the two-sided
Mann-Whitney U test (Wilcoxon rank-sum) between them, with its effect size auc = U / (n_a n_b) (the probability that
an object of class_a has the larger value, ties counted half) and the differences of medians and means. Classes are
the values of class_column, or with class_sign the sign of a numeric class_column ("<column> > 0", "< 0"; = 0 is in
neither class unless named). One row per by-group; n_missing counts the objects of the two classes without a
value, n_unclassified the objects in neither class (no class value, or a sign class not compared). Knows nothing of what the objects or the value are."""
import numpy as np
import pandas as pd
from scipy import stats

from ._common import outputs, read_table, write_table
from .feature_association import sign_labels

STATS = ['class_a', 'class_b', 'n_a', 'n_b', 'n_missing', 'n_unclassified', 'mean_a', 'mean_b', 'median_a', 'median_b',
         'median_difference', 'mean_difference', 'U', 'p', 'auc', 'not_evaluable']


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


def run(ctx, inputs, params):
    obj = inputs['table'][0]
    frame = read_table(obj.path)[0]
    column, by = params['class_column'], list(params['by'])
    labels = sign_labels(frame[column], column) if params['class_sign'] else \
        frame[column].astype(object).where(frame[column].notna(), None)
    classes = list(params['classes']) or ([f'{column} > 0', f'{column} < 0'] if params['class_sign'] else [])
    pairs = [list(p) for p in params.get('class_pairs') or []] or [classes]
    if any(len(p) != 2 for p in pairs):
        raise ValueError(f'classes (or each of class_pairs) names the two classes compared (class_a, class_b); got {pairs}')
    frame = frame.assign(_class=labels, _value=pd.to_numeric(frame[params['value_column']], errors='coerce'))
    rows = []
    for key, part in (frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]):
        key = key if isinstance(key, tuple) else (key,)
        ok = np.isfinite(part._value.to_numpy(float))
        for first, second in pairs:
            a = part._value[ok & part._class.eq(first).to_numpy()].to_numpy(float)
            b = part._value[ok & part._class.eq(second).to_numpy()].to_numpy(float)
            in_classes = part._class.isin([first, second]).to_numpy()
            rows.append(dict(zip(by, key), value=params['value_name'] or params['value_column'], class_a=first,
                             class_b=second, n_missing=int((in_classes & ~ok).sum()),
                             n_unclassified=int((~in_classes).sum()), **compare(a, b)))
    table = pd.DataFrame(rows, columns=[*by, 'value', *STATS])
    meta = dict(parameters=params, source=obj.object_id,
                test='scipy.stats.mannwhitneyu, alternative two-sided (exact for small samples without ties, else '
                     'normal approximation with tie and continuity correction, scipy defaults); objects taken as independent')
    # one file per use (result_key), so the delivered path does not depend on what else a plan compares
    where = 'result/class_comparison/' + params['result_key'] + '.parquet'
    return outputs({'comparison': write_table(ctx, where, table, meta, tsv=True)},
                   {'comparison': meta})

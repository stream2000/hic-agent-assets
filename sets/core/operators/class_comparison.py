"""Two classes of objects compared on one per-object value: per class n, mean and median, and the two-sided
Mann-Whitney U test (Wilcoxon rank-sum) between them, with its effect size auc = U / (n_a n_b) (the probability that
an object of class_a has the larger value, ties counted half) and the differences of medians and means. Classes are
the values of class_column, or with class_sign the sign of a numeric class_column ("<column> > 0", "< 0"; = 0 is in
neither class unless named). One row per by-group; n_missing counts the objects of the two classes without a
value, n_unclassified the objects in neither class (no class value, or a sign class not compared). Knows nothing of what the objects or the value are."""
import numpy as np
import pandas as pd
from scipy import stats

from ._class_comparison import DIFFERENCE_KIND, RATIO_KIND, compare, estimate_unit, signed_scale
from ._common import outputs, read_table, write_table
from ._columns import column_of
from .feature_association import sign_labels

STATS = ['class_a', 'class_b', 'n_a', 'n_b', 'n_missing', 'n_unclassified', 'mean_a', 'mean_b', 'median_a', 'median_b',
         'median_difference', 'mean_difference', 'U', 'p', 'auc', 'not_evaluable']
MULTICLASS_STATS = ['spearman_rho', 'spearman_p', 'reference_condition', 'reference_median', 'median_ratio',
                    'median_difference_to_reference', 'estimate_kind', 'estimate_unit']


def compare_rest(frame, params):
    """One row per observed class and by-group, plus a denominator from comparable reference tracks."""
    by, strata = list(params['by']), list(params['reference_strata'])
    profile = params.get('interval_profile', True)
    reference = params['reference_condition']
    background = params['reference_scope']
    own = background == 'own_all'
    if own:        # the genome-wide median of each group's own measured intervals (no reference condition needed)
        strata = list(by)
    if reference is not None and not own and ('condition' not in by or not set(strata) <= set(by)):
        raise ValueError('the reference condition and reference strata must be columns in by')
    records, baselines = [], []
    groups = frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]
    for key, part in groups:
        scope = dict(zip(by, key))
        values = part._value.to_numpy(float)
        labelled = part._class.notna().to_numpy()
        finite = np.isfinite(values)
        valid = labelled & finite
        if own or (background == 'reference_all' and reference is not None and scope['condition'] == reference):
            baselines.append({**scope, 'reference_median': part._value[finite].median()})
        for label in sorted(part._class.dropna().unique(), key=str):
            member = part._class.eq(label).fillna(False).to_numpy(dtype=bool)
            focal, rest = values[valid & member], values[valid & ~member]
            readout = compare(focal, rest)
            if profile:
                rho, p = np.nan, np.nan
                if len(focal) and len(rest) and np.ptp(values[valid]):
                    rho, p = stats.spearmanr(member[valid].astype(int), values[valid])
                readout.update(spearman_rho=rho, spearman_p=p)
            records.append(dict(scope, value=params['value_name'] or params['value_column'], class_a=label,
                                class_b='all other classes', n_missing=int((labelled & ~finite).sum()),
                                n_unclassified=int((~labelled).sum()), _minimum=float(values[finite].min()) if finite.any() else np.nan,
                                **readout))
    columns = [*by, 'value', *STATS]
    if not profile:
        return pd.DataFrame(records, columns=columns)
    table = pd.DataFrame(records, columns=[*columns, 'spearman_rho', 'spearman_p', '_minimum'])
    table['reference_condition'] = None if own else reference      # own_all reads no reference condition
    if reference is not None and background == 'reference_class':
        strata.append('class_a')
        baselines = table.loc[table.condition.eq(reference), strata + ['median_a']].rename(
            columns={'median_a': 'reference_median'})
    else:
        baselines = pd.DataFrame(baselines, columns=[*by, 'reference_median'])
    if baselines.empty:
        table['reference_median'] = np.nan
    elif strata:
        medians = baselines.groupby(strata, sort=False, dropna=False, as_index=False).reference_median.median()
        table = table.merge(medians, on=strata, how='left', sort=False)
    else:
        table['reference_median'] = baselines.reference_median.median()
    # a ratio of medians is a quantity only on a positive scale; on a signed one (declared log or standardised unit, a value below
    # zero, or a reference median not above zero) the estimate is the difference in the track's own units and median_ratio is empty
    units = table['signal_unit'] if 'signal_unit' in table else pd.Series(None, index=table.index, dtype=object)
    signed = np.array([signed_scale(u, m, r) for u, m, r in zip(units, table['_minimum'], table.reference_median)], dtype=bool)
    ratio = table.median_a / table.reference_median.replace(0, np.nan)
    table['median_ratio'] = ratio.where(~signed)
    table['median_difference_to_reference'] = (table.median_a - table.reference_median).where(signed)
    table['estimate_kind'] = np.where(signed, DIFFERENCE_KIND, RATIO_KIND)
    table['estimate_unit'] = [estimate_unit(sg, u) for sg, u in zip(signed, units)]
    return table[[*by, 'value', *STATS, *MULTICLASS_STATS]]


def compare_pairs(frame, params):
    column, by = params['class_column'], list(params['by'])
    classes = list(params['classes']) or ([f'{column} > 0', f'{column} < 0'] if params['class_sign'] else [])
    pairs = [list(p) for p in params.get('class_pairs') or []] or [classes]
    if any(len(p) != 2 for p in pairs):
        raise ValueError(f'classes (or each of class_pairs) names the two classes compared (class_a, class_b); got {pairs}')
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
    return pd.DataFrame(rows, columns=[*by, 'value', *STATS])


def run(ctx, inputs, params):
    obj = inputs['table'][0]
    frame = read_table(obj.path)[0]
    column = column_of(frame.columns, params['class_column'])
    labels = sign_labels(frame[column], column) if params['class_sign'] else \
        frame[column].astype(object).where(frame[column].notna(), None)
    frame = frame.assign(_class=labels, _value=pd.to_numeric(frame[column_of(frame.columns, params['value_column'])], errors='coerce'))
    multiclass = params.get('one_vs_rest', False)
    table = compare_rest(frame, params) if multiclass else compare_pairs(frame, params)
    meta = dict(parameters=params, source=obj.object_id,
                test='scipy.stats.mannwhitneyu, alternative two-sided (exact for small samples without ties, else '
                     'normal approximation with tie and continuity correction, scipy defaults); objects taken as independent')
    if multiclass and params.get('interval_profile', True):
        meta.update(membership='scipy.stats.spearmanr with binary class membership on finite labelled intervals',
                    baseline='median of comparable reference tracks\' medians, with the selected reference scope')
    # one file per use (result_key), so the delivered path does not depend on what else a plan compares
    where = 'result/class_comparison/' + params['result_key'] + '.parquet'
    return outputs({'comparison': write_table(ctx, where, table, meta, tsv=True)},
                   {'comparison': meta})

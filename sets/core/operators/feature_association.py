"""Association across objects of two per-object quantities: Spearman (main) and Pearson correlation, with object
bootstrap intervals, optionally within strata of a column and after removing a column's category means or a linear
covariate. Knows nothing of what the objects or quantities are: the caller names the key, the columns and the strata."""
import numpy as np
import pandas as pd
from scipy import stats

from ._class_comparison import compare
from ._common import align_chromosomes, data_chroms, outputs, read_table, require_bin_matches, write_table
from ._columns import column_of

STATS = ['n', 'n_missing', 'n_controls', 'spearman', 'spearman_low', 'spearman_high', 'spearman_p',
         'pearson', 'pearson_low', 'pearson_high', 'pearson_p', 'bootstrap_valid', 'not_evaluable']
# resampled values held at once: the bootstrap draws its reps in chunks of CELLS // n, which depends only on n, so the
# same objects and seed give the same draws
CELLS = 2_000_000


def sign_labels(values, column):
    """Stratum of each row by the sign of a numeric column, named by that column; missing stays missing."""
    v = pd.to_numeric(values, errors='coerce').to_numpy(float)
    out = np.where(v > 0, f'{column} > 0', np.where(v < 0, f'{column} < 0', f'{column} = 0')).astype(object)
    out[~np.isfinite(v)] = None
    return out


def joined(x, y, keys, by, x_column, y_column, extra, same):
    """One row per object (keys) and by-group: x_column from x, y_column from y, the extra columns (strata,
    residual strata, covariate) from x. Objects in only one table stay, with the other quantity missing."""
    on = [*keys, *by]
    for name, frame in (('x', x), ('y', y)):
        if frame.duplicated(on).any():
            raise ValueError(f'{name} table has several rows for one object: give keys/by that make {on} unique per row')
    left = x[on + [c for c in dict.fromkeys(extra) if c not in on]].assign(_x=x[x_column].to_numpy())
    if same:
        return left.assign(_y=x[y_column].to_numpy())
    right = y[on].assign(_y=y[y_column].to_numpy())
    return left.merge(right, on=on, how='outer', validate='one_to_one', indicator=coordinate_keys(on))


def coordinate_keys(keys):
    return {'chrom', 'start'} <= set(keys)


def _ranks(a):
    return stats.rankdata(a, axis=-1)


def _pearson(a, b):
    """Row-wise Pearson r of 2-D arrays; NaN where a row of either is constant."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (a * b).sum(axis=-1) / np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
    return np.clip(r, -1.0, 1.0)


def _residual(a, groups=None, covariate=None):
    """Row-wise residuals: a minus its mean within each group code, or minus its least-squares line on covariate."""
    if groups is not None:
        out = a.astype(float).copy()
        for g in np.unique(groups):
            mask = groups == g
            count = mask.sum(axis=-1, keepdims=True)
            with np.errstate(invalid='ignore'):
                mean = np.where(mask, a, 0.0).sum(axis=-1, keepdims=True) / count
            out = np.where(mask, a - mean, out)
        return out
    if covariate is not None:
        c = covariate - covariate.mean(axis=-1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            slope = (c * a).sum(axis=-1, keepdims=True) / (c * c).sum(axis=-1, keepdims=True)
        return a - a.mean(axis=-1, keepdims=True) - slope * c
    return a


def correlations(x, y, groups=None, covariate=None):
    """(Spearman, Pearson) per row of 2-D x, y (one row per resample); x and y residualised first when groups or
    covariate is given. NaN where x or y is constant on its own (before any residual)."""
    flat = (np.ptp(x, axis=-1) == 0) | (np.ptp(y, axis=-1) == 0)
    if covariate is not None:
        flat |= np.ptp(covariate, axis=-1) == 0
    rx, ry = _residual(x, groups, covariate), _residual(y, groups, covariate)
    spearman, pearson = _pearson(_ranks(rx), _ranks(ry)), _pearson(rx, ry)
    spearman[flat], pearson[flat] = np.nan, np.nan
    return spearman, pearson


def p_value(r, n, controls):
    """Two-sided p of a correlation by the t distribution with n - 2 - controls degrees of freedom (scipy's
    pearsonr/spearmanr for controls = 0; a partial correlation's for controls > 0). Objects taken as independent."""
    df = n - 2 - controls
    if not np.isfinite(r) or df < 1:
        return np.nan
    if abs(r) >= 1:
        return 0.0
    return float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df))


def one_row(x, y, groups, covariate, reps, seed, tail):
    """The statistics of one set of objects (1-D arrays, rows already finite): point values, p, and the percentile
    interval over `reps` resamples of the objects with replacement (residuals recomputed in every resample)."""
    n = len(x)
    controls = len(np.unique(groups)) - 1 if groups is not None else int(covariate is not None)
    row = dict(n=n, n_controls=controls, spearman=np.nan, spearman_low=np.nan, spearman_high=np.nan,
               spearman_p=np.nan, pearson=np.nan, pearson_low=np.nan, pearson_high=np.nan, pearson_p=np.nan,
               bootstrap_valid=0, not_evaluable='')
    if n - 2 - controls < 1:
        row['not_evaluable'] = f'too few objects ({n}) for a correlation' + (f' with {controls} controls' if controls else '')
        return row
    lift = lambda a: None if a is None else a[None, :]
    s, p = correlations(x[None, :], y[None, :], lift(groups), lift(covariate))
    if not np.isfinite(s[0]):
        row['not_evaluable'] = 'one of the two quantities (or the covariate) is constant over these objects'
        return row
    row.update(spearman=float(s[0]), pearson=float(p[0]),
               spearman_p=p_value(float(s[0]), n, controls), pearson_p=p_value(float(p[0]), n, controls))
    if reps <= 0:
        return row
    rng = np.random.default_rng(seed)
    chunk = max(1, CELLS // n)
    boot_s, boot_p = [], []
    for start in range(0, reps, chunk):
        idx = rng.integers(0, n, size=(min(chunk, reps - start), n))
        pick = lambda a: None if a is None else a[idx]
        bs, bp = correlations(x[idx], y[idx], pick(groups), pick(covariate))
        boot_s.append(bs)
        boot_p.append(bp)
    boot_s, boot_p = np.concatenate(boot_s), np.concatenate(boot_p)
    ok = np.isfinite(boot_s) & np.isfinite(boot_p)
    if ok.any():
        row.update(spearman_low=float(np.quantile(boot_s[ok], tail)), spearman_high=float(np.quantile(boot_s[ok], 1 - tail)),
                   pearson_low=float(np.quantile(boot_p[ok], tail)), pearson_high=float(np.quantile(boot_p[ok], 1 - tail)))
    row['bootstrap_valid'] = int(ok.sum())
    return row


def associate(frame, by, x_name, y_name, x_column, y_column, strata=None, residual_strata=None,
              residual_covariate=None, reps=1000, seed=714, tail=0.025):
    """Rows per by-group: all objects; each stratum of the `_stratum` column; after removing the mean of each
    `residual_strata` category; after linear removal of `residual_covariate`. frame has _x, _y (and _stratum,
    _group, _covariate as given)."""
    finite = np.isfinite(frame._x.to_numpy(float)) & np.isfinite(frame._y.to_numpy(float))
    frame = frame.assign(_ok=finite)
    rows = []
    groups = frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        head = dict(zip(by, key), x=x_name, x_column=x_column, y=y_name, y_column=y_column)
        scopes = [('all', '', part.index[part._ok], None, None)]
        if strata:
            labels = part._stratum
            order = sorted(labels.dropna().unique(), key=str)
            scopes += [('stratum', s, part.index[part._ok & labels.eq(s)], None, None) for s in order]
        if residual_strata:
            have = part._ok & part._group.notna()
            scopes.append(('residual_strata', residual_strata, part.index[have], '_group', None))
        if residual_covariate:
            have = part._ok & np.isfinite(pd.to_numeric(part._covariate, errors='coerce').to_numpy(float))
            scopes.append(('residual_covariate', residual_covariate, part.index[have], None, '_covariate'))
        for scope, stratum, index, group_col, cov_col in scopes:
            sub = frame.loc[index]
            g = pd.factorize(sub[group_col])[0] if group_col else None
            c = sub[cov_col].to_numpy(float) if cov_col else None
            among = part if scope != 'stratum' else part[part._stratum.eq(stratum)]
            stat = one_row(sub._x.to_numpy(float), sub._y.to_numpy(float), g, c, reps, seed, tail)
            rows.append(dict(head, scope=scope, stratum=stratum, **stat, n_missing=int(len(among) - len(sub))))
    cols = [*by, 'x', 'x_column', 'y', 'y_column', 'scope', 'stratum', *STATS]
    return pd.DataFrame(rows, columns=cols)


def quantile_contrast(frame, by, params):
    """One top-versus-bottom comparison per group, on complete pairs."""
    q = params.get('quantile_contrast_cut')
    if q is None or not 0 < q < 0.5:
        raise ValueError('quantile_contrast_cut must be between 0 and 0.5 when quantile_contrast is enabled')
    rows = []
    groups = frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        x, y = part._x.to_numpy(float), part._y.to_numpy(float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        lower, upper = np.quantile(x, [q, 1 - q]) if len(x) else (np.nan, np.nan)
        top, bottom = y[x > upper], y[x < lower]
        binary = len(y) > 0 and np.isin(y, [0, 1]).all()
        row = dict(zip(by, key), x=params['x_name'] or params['x_column'], x_column=params['x_column'],
                   y=params['y_name'] or params['y_column'], y_column=params['y_column'],
                   response='binary' if binary else 'numeric', quantile=q, top_cut=upper, bottom_cut=lower,
                   n_top=len(top), n_bottom=len(bottom), n_missing=len(part)-len(x),
                   n_middle=len(x)-len(top)-len(bottom), not_evaluable='')
        if binary:
            top_yes, bottom_yes = int(top.sum()), int(bottom.sum())
            row.update(fraction_top=top_yes / len(top) if len(top) else np.nan,
                       fraction_bottom=bottom_yes / len(bottom) if len(bottom) else np.nan)
            if len(top) and len(bottom):
                fisher = stats.fisher_exact([[top_yes, len(top) - top_yes],
                                             [bottom_yes, len(bottom) - bottom_yes]], alternative='two-sided')
                row.update(odds_ratio=fisher.statistic, p=fisher.pvalue)
        else:
            rank = compare(top, bottom)
            row.update(mean_top=rank['mean_a'], mean_bottom=rank['mean_b'],
                       median_top=rank['median_a'], median_bottom=rank['median_b'],
                       U=rank['U'], auc=rank['auc'], p=rank['p'])
        if not len(top) or not len(bottom):
            row['not_evaluable'] = 'one or both quantile tails have no objects'
        rows.append(row)
    return pd.DataFrame(rows, columns=contrast_columns(by))


def contrast_columns(by):
    return [*by, 'x', 'x_column', 'y', 'y_column', 'response', 'quantile', 'top_cut', 'bottom_cut',
            'n_top', 'n_bottom', 'n_missing', 'n_middle', 'fraction_top', 'fraction_bottom', 'odds_ratio',
            'mean_top', 'mean_bottom', 'median_top', 'median_bottom', 'U', 'auc', 'p', 'not_evaluable']


def run(ctx, inputs, params):
    x_obj, y_obj = inputs['x'][0], inputs['y'][0]
    x = read_table(x_obj.path)[0]
    same = y_obj.path == x_obj.path
    y = x if same else read_table(y_obj.path)[0]
    keys, by = list(params['keys']), list(params['by'])
    params = {**params, 'x_column': column_of(x.columns, params['x_column']), 'y_column': column_of(y.columns, params['y_column'])}
    strata, residual, covariate = params['strata'], params['residual_strata'], params['residual_covariate']
    extra = [c for c in (strata, residual, covariate) if c]
    genomic = not same and coordinate_keys([*keys, *by])
    if genomic:
        x_ref, y_ref = (obj.facts.get('reference') or {} for obj in (x_obj, y_obj))
        x_assembly, y_assembly = (obj.facts.get('assembly') or ref.get('assembly')
                                  for obj, ref in ((x_obj, x_ref), (y_obj, y_ref)))
        if x_assembly and y_assembly and x_assembly != y_assembly:
            raise ValueError(f"Coordinate keys need one assembly. {x_obj.object_id} uses {x_assembly} and "
                             f"{y_obj.object_id} uses {y_assembly}. Supply both tables on the same assembly.")
        x = x.assign(chrom=x.chrom.astype(str)) if 'chrom' in x else x
        original_y = y
        if 'chrom' in x and 'chrom' in y:
            y = align_chromosomes(x, y, data_chroms(x_obj), data_chroms(y_obj))
    frame = joined(x, y, keys, by, params['x_column'], params['y_column'], extra, same)
    coverage = {}
    if genomic:
        matches = int(frame.pop('_merge').eq('both').sum())
        require_bin_matches(x, original_y, matches, f"track {y_obj.object_id}")
        coverage['fraction_covered'] = matches / len(x) if len(x) else None
    reference = params['reference_condition']
    if reference is not None and 'condition' in by:
        frame = frame[frame.condition.ne(reference)]
    if strata:
        frame['_stratum'] = sign_labels(frame[strata], strata) if params['strata_sign'] else frame[strata].astype(object).where(frame[strata].notna(), None)
    if residual:
        frame['_group'] = frame[residual]
    if covariate:
        frame['_covariate'] = pd.to_numeric(frame[covariate], errors='coerce')
    frame = frame.reset_index(drop=True)
    table = associate(frame, by, params['x_name'] or params['x_column'], params['y_name'] or params['y_column'],
                      params['x_column'], params['y_column'], strata, residual, covariate,
                      params['bootstrap_reps'], params['bootstrap_seed'], params['interval_tail'])
    meta = dict(parameters=params, x_source=x_obj.object_id, y_source=y_obj.object_id,
                resampling='objects with replacement within each row\'s set (a stratum within itself); residuals '
                           'recomputed in every resample; percentile interval',
                p_value='t distribution, n - 2 - n_controls degrees of freedom, objects taken as independent')
    where = 'result/feature_association/' + params['result_key']
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    unused = {**({'reference_condition': 'by has no condition column'} if reference is not None and 'condition' not in by else {}),
              **({'strata_sign': 'no strata column given'} if params['strata_sign'] and not strata else {})}
    files = {'associations': write_table(ctx, where + '/associations.parquet', table, meta, tsv=True)}
    facts = {'associations': meta}
    # Every declared output is written (the engine collects each one); off, the contrast table has no rows and the
    # fragment does not deliver it (when: $quantile_contrast).
    if params.get('quantile_contrast'):
        contrast = quantile_contrast(frame, by, params)
        contrast_meta = dict(parameters=params, x_source=x_obj.object_id, y_source=y_obj.object_id,
                             cut='linear quantile on complete pairs; objects tied at either cut excluded',
                             tests='two-sided Fisher exact for binary values, Mann–Whitney U for numeric values')
    else:
        contrast = pd.DataFrame(columns=contrast_columns(by))
        contrast_meta = dict(parameters=params, x_source=x_obj.object_id, y_source=y_obj.object_id,
                             computed=False, why='quantile_contrast is off')
    files['contrast'] = write_table(ctx, where + '/quantile_contrast.parquet', contrast, contrast_meta, tsv=True)
    facts['contrast'] = contrast_meta
    return outputs(files, facts, {**coverage, **({'unused_params': unused} if unused else {})})

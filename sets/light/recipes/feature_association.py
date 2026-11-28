"""feature_association: how two per-object quantities go together across the same objects (loops, domains, bins,
genes): Spearman rho (main) and Pearson r with n, two-sided t p and a percentile object-bootstrap interval; the same
within strata of a column, after removing a column's category means, and after removing a linear covariate; optionally
the top and bottom quantiles of x compared on y.

Inputs: x (a table; a per-sample result is stacked with sample and condition columns); y (optional: a second table
joined to x by keys and by; omitted = both columns from x). Params: x_column, y_column, x_name, y_name, keys, by,
reference_condition, strata, strata_sign, residual_strata, residual_covariate, bootstrap_reps, bootstrap_seed,
interval_tail, quantile_contrast_cut.

A port of the old feature_association operator (tag compile-final-20261126), the same numerics:
- pairs: one row per object and by-group with both quantities finite; objects in only one table are counted missing;
- spearman = Pearson r of the average ranks (of the residuals on residual lines); p by the t distribution with
  n - 2 - n_controls degrees of freedom (n_controls = categories - 1, or 1 for a covariate), objects independent;
- interval: percentile interval of bootstrap_reps resamples of the line's objects with replacement (residuals
  recomputed in each), numpy default_rng(bootstrap_seed), draws in chunks of 2,000,000 // n so the same objects and
  seed give the same draws; a resample with a constant quantity is dropped (bootstrap_valid counts the rest);
- strata by sign: '<col> > 0', '<col> < 0', '<col> = 0'; a missing stratum value is in no stratum;
- quantile contrast: cuts at the linear quantiles q and 1 - q of x over complete pairs, objects strictly beyond each cut
  (ties at a cut excluded); y binary (all 0/1): fractions and two-sided Fisher exact; else Mann-Whitney U two-sided,
  auc = U / (n_top n_bottom).
Spatial reading (_spatial.py; permutation=circular_shift, on every line when x has chrom and start): p_perm =
Spearman rho against permutations circular shifts of y along each chromosome's objects (the objects with both values,
in genome order; y moved by whole objects, x fixed; on a residual line y's residual is moved), and
spearman_block_low/high = the 95 % interval of rho from resampling chromosome arms (bootstrap_blocks; residuals refitted
in each draw with the multiplicities as weights). Seeded by seed."""
import numpy as np
import pandas as pd
from scipy import stats

from _hic import Timer, read_job, write_result
from _spatial import arm_blocks, headline, spearman_reading

STATS = ['n', 'n_missing', 'n_controls', 'spearman', 'spearman_low', 'spearman_high', 'spearman_p',
         'pearson', 'pearson_low', 'pearson_high', 'pearson_p', 'bootstrap_valid', 'not_evaluable']
SPATIAL = ['spearman_block_low', 'spearman_block_high', 'n_blocks', 'p_perm', 'p_perm_above', 'p_perm_below',
           'perm_rho_mean', 'perm_rho_sd', 'perm_rho_low', 'perm_rho_high', 'perm_draws']
CONTRAST = ['x', 'x_column', 'y', 'y_column', 'response', 'quantile', 'top_cut', 'bottom_cut', 'n_top', 'n_bottom',
            'n_missing', 'n_middle', 'fraction_top', 'fraction_bottom', 'odds_ratio', 'mean_top', 'mean_bottom',
            'median_top', 'median_bottom', 'U', 'auc', 'p', 'not_evaluable']
CELLS = 2_000_000


def read_input(spec):
    """One table from a path, or a per-sample result ([{label, path, group}]) stacked with sample and condition."""
    if isinstance(spec, list):
        parts = []
        for x in spec:
            t = pd.read_csv(x['path'], sep='\t')
            parts.append(t.assign(**{k: v for k, v in (('sample', x['label']), ('condition', x.get('group')))
                                     if k not in t.columns}))
        return pd.concat(parts, ignore_index=True)
    if isinstance(spec, dict):
        raise ValueError('give one table (a path or a measure result), not a dict of tables')
    return pd.read_csv(spec, sep='\t')


def column_of(columns, name):
    """A header name, or a 1-based position (digits) for a column with a blank header (old _columns.column_of)."""
    name = str(name)
    if name in columns:
        return name
    if name.isdigit() and 1 <= int(name) <= len(columns):
        return list(columns)[int(name) - 1]
    raise ValueError(f'column {name!r} is not in the table (columns: {list(columns)})')


def respell(x, y):
    """y's chromosome names spelled as x's when they differ only by a 'chr' prefix (same assembly)."""
    if 'chrom' not in x or 'chrom' not in y:
        return y
    xs = set(x.chrom.astype(str))
    bare = {c.removeprefix('chr'): c for c in xs}
    return y.assign(chrom=[c if c in xs else bare.get(c.removeprefix('chr'), c) for c in y.chrom.astype(str)])


def sign_labels(values, column):
    v = pd.to_numeric(values, errors='coerce').to_numpy(float)
    out = np.where(v > 0, f'{column} > 0', np.where(v < 0, f'{column} < 0', f'{column} = 0')).astype(object)
    out[~np.isfinite(v)] = None
    return out


def _pearson(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (a * b).sum(axis=-1) / np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
    return np.clip(r, -1.0, 1.0)


def _residual(a, groups=None, covariate=None):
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
    flat = (np.ptp(x, axis=-1) == 0) | (np.ptp(y, axis=-1) == 0)
    if covariate is not None:
        flat |= np.ptp(covariate, axis=-1) == 0
    rx, ry = _residual(x, groups, covariate), _residual(y, groups, covariate)
    spearman, pearson = _pearson(stats.rankdata(rx, axis=-1), stats.rankdata(ry, axis=-1)), _pearson(rx, ry)
    spearman[flat], pearson[flat] = np.nan, np.nan
    return spearman, pearson


def p_value(r, n, controls):
    df = n - 2 - controls
    if not np.isfinite(r) or df < 1:
        return np.nan
    if abs(r) >= 1:
        return 0.0
    return float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df))


def one_row(x, y, groups, covariate, reps, seed, tail):
    n = len(x)
    controls = len(np.unique(groups)) - 1 if groups is not None else int(covariate is not None)
    row = dict(n=n, n_controls=controls, spearman=np.nan, spearman_low=np.nan, spearman_high=np.nan,
               spearman_p=np.nan, pearson=np.nan, pearson_low=np.nan, pearson_high=np.nan, pearson_p=np.nan,
               bootstrap_valid=0, not_evaluable='')
    if n - 2 - controls < 1:
        row['not_evaluable'] = f'too few objects ({n}) for a correlation' + (f' with {controls} controls' if controls else '')
        return row
    lift = (lambda a: None if a is None else a[None, :])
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
        pick = (lambda a: None if a is None else a[idx])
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


def associate(frame, by, names, strata, residual, covariate, reps, seed, tail, spatial=None):
    finite = np.isfinite(frame._x.to_numpy(float)) & np.isfinite(frame._y.to_numpy(float))
    frame = frame.assign(_ok=finite)
    rows = []
    for key, part in (frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]):
        key = key if isinstance(key, tuple) else (key,)
        head = dict(zip(by, key), **names)
        scopes = [('all', '', part.index[part._ok], None, None)]
        if strata:
            labels = part._stratum
            scopes += [('stratum', s, part.index[part._ok & labels.eq(s)], None, None)
                       for s in sorted(labels.dropna().unique(), key=str)]
        if residual:
            scopes.append(('residual_strata', residual, part.index[part._ok & part._group.notna()], '_group', None))
        if covariate:
            have = part._ok & np.isfinite(pd.to_numeric(part._covariate, errors='coerce').to_numpy(float))
            scopes.append(('residual_covariate', covariate, part.index[have], None, '_covariate'))
        for scope, stratum, index, group_col, cov_col in scopes:
            sub = frame.loc[index]
            g = pd.factorize(sub[group_col])[0] if group_col else None
            c = sub[cov_col].to_numpy(float) if cov_col else None
            among = part if scope != 'stratum' else part[part._stratum.eq(stratum)]
            stat = one_row(sub._x.to_numpy(float), sub._y.to_numpy(float), g, c, reps, seed, tail)
            if spatial and np.isfinite(stat['spearman']):
                stat.update(spearman_reading(sub._x.to_numpy(float), sub._y.to_numpy(float), sub._chrom.to_numpy(str),
                                             sub._pos.to_numpy(np.int64), sub._block.to_numpy(int), groups=g,
                                             covariate=c, draws=spatial['draws'], seed=spatial['seed']))
                stat['spearman_block_low'], stat['spearman_block_high'] = stat.pop('rho_block_low'), stat.pop('rho_block_high')
            rows.append(dict(head, scope=scope, stratum=stratum, **stat, n_missing=int(len(among) - len(sub))))
    return pd.DataFrame(rows, columns=[*by, 'x', 'x_column', 'y', 'y_column', 'scope', 'stratum', *STATS,
                                       *(SPATIAL if spatial else [])])


def quantile_contrast(frame, by, names, q):
    rows = []
    for key, part in (frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]):
        key = key if isinstance(key, tuple) else (key,)
        x, y = part._x.to_numpy(float), part._y.to_numpy(float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        lower, upper = np.quantile(x, [q, 1 - q]) if len(x) else (np.nan, np.nan)
        top, bottom = y[x > upper], y[x < lower]
        binary = len(y) > 0 and np.isin(y, [0, 1]).all()
        row = dict(zip(by, key), **names, response='binary' if binary else 'numeric', quantile=q, top_cut=upper,
                   bottom_cut=lower, n_top=len(top), n_bottom=len(bottom), n_missing=len(part) - len(x),
                   n_middle=len(x) - len(top) - len(bottom), not_evaluable='')
        if binary:
            top_yes, bottom_yes = int(top.sum()), int(bottom.sum())
            row.update(fraction_top=top_yes / len(top) if len(top) else np.nan,
                       fraction_bottom=bottom_yes / len(bottom) if len(bottom) else np.nan)
            if len(top) and len(bottom):
                f = stats.fisher_exact([[top_yes, len(top) - top_yes], [bottom_yes, len(bottom) - bottom_yes]],
                                       alternative='two-sided')
                row.update(odds_ratio=f.statistic, p=f.pvalue)
        else:
            if len(top):
                row.update(mean_top=float(top.mean()), median_top=float(np.median(top)))
            if len(bottom):
                row.update(mean_bottom=float(bottom.mean()), median_bottom=float(np.median(bottom)))
            if len(top) and len(bottom):
                u = stats.mannwhitneyu(top, bottom, alternative='two-sided')
                row.update(U=float(u.statistic), p=float(u.pvalue), auc=float(u.statistic) / (len(top) * len(bottom)))
        if not len(top) or not len(bottom):
            row['not_evaluable'] = 'one or both quantile tails have no objects'
        rows.append(row)
    return pd.DataFrame(rows, columns=[*by, *CONTRAST])


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    x = read_input(job['inputs']['x'])
    same = not job['inputs'].get('y')
    y = x if same else read_input(job['inputs']['y'])
    if p.get('x_column') is None or p.get('y_column') is None:
        raise ValueError(f'feature_association needs x_column= and y_column= (x columns: {list(x.columns)}'
                         + ('' if same else f'; y columns: {list(y.columns)}') + ')')
    xc, yc = column_of(x.columns, p['x_column']), column_of(y.columns, p['y_column'])
    keys, by = list(p.get('keys') or []), list(p.get('by') or [])
    if not keys:
        keys = ['feature_id'] if 'feature_id' in x.columns else [c for c in ('chrom', 'start', 'end') if c in x.columns]
    on = [*keys, *by]
    for name, frame in (('x', x), ('y', y)):
        missing = [c for c in on if c not in frame.columns]
        if missing:
            raise ValueError(f'table {name} has no columns {missing} (keys {keys}, by {by}); columns: {list(frame.columns)}')
        if not same or name == 'x':
            if frame.duplicated(on).any():
                raise ValueError(f'table {name} has several rows for one object: give keys/by that make {on} unique')
    strata, residual, covariate = p.get('strata'), p.get('residual_strata'), p.get('residual_covariate')
    extra = [c for c in dict.fromkeys(c for c in (strata, residual, covariate) if c) if c not in on]
    for c in extra:
        if c not in x.columns:
            raise ValueError(f'column {c!r} (strata / residual) is not in table x: {list(x.columns)}')
    facts = {}
    left = x[on + extra].assign(_x=pd.to_numeric(x[xc], errors='coerce').to_numpy())
    if 'chrom' in x.columns and 'start' in x.columns:      # positions for the spatial reading (x's objects)
        left = left.assign(_chrom=x.chrom.astype(str).to_numpy(), _pos=pd.to_numeric(x.start, errors='coerce').to_numpy())
    if same:
        frame = left.assign(_y=pd.to_numeric(x[yc], errors='coerce').to_numpy())
    else:
        y = respell(x, y)
        frame = left.merge(y[on].assign(_y=pd.to_numeric(y[yc], errors='coerce').to_numpy()), on=on, how='outer',
                           validate='one_to_one', indicator=True)
        matched = int(frame.pop('_merge').eq('both').sum())
        if len(x) and len(y) and not matched:
            raise ValueError(f'no object of x matches one of y on {on}: check the key columns, chromosome spelling and '
                             f'bin edges (x {x[on].head(2).to_dict("records")}, y {y[on].head(2).to_dict("records")})')
        facts.update(n_x=int(len(x)), n_y=int(len(y)), n_matched=matched)
    ref = p.get('reference_condition')
    if ref is not None:
        if 'condition' not in by:
            raise ValueError('reference_condition leaves out a condition only when by has condition')
        frame = frame[frame.condition.ne(ref)]
    if strata:
        frame['_stratum'] = (sign_labels(frame[strata], strata) if p.get('strata_sign')
                             else frame[strata].astype(object).where(frame[strata].notna(), None))
    elif p.get('strata_sign'):
        raise ValueError('strata_sign needs strata= (the column whose sign makes the strata)')
    if residual:
        frame['_group'] = frame[residual]
    if covariate:
        frame['_covariate'] = pd.to_numeric(frame[covariate], errors='coerce')
    frame = frame.reset_index(drop=True)
    names = dict(x=p.get('x_name') or xc, x_column=xc, y=p.get('y_name') or yc, y_column=yc)
    notes = []
    spatial = None
    if p.get('permutation', 'circular_shift') != 'none':
        pairs = np.isfinite(frame._x.to_numpy(float)) & np.isfinite(frame._y.to_numpy(float))
        placed = (frame._chrom.notna() & frame._pos.notna()).to_numpy() if '_chrom' in frame else np.zeros(len(frame), bool)
        if placed[pairs].all() and pairs.any():
            arms = (job.get('references') or {}).get('arms') if p.get('bootstrap_blocks', 'arms') == 'arms' else None
            block, _, kind = arm_blocks(frame._chrom[placed].astype(str), frame._pos[placed].astype(np.int64), arms, notes)
            frame['_block'] = -1
            frame.loc[placed, '_block'] = block
            frame['_chrom'] = frame._chrom.fillna('').astype(str)
            frame['_pos'] = frame._pos.fillna(-1).astype(np.int64)
            spatial = {'draws': int(p['permutations']), 'seed': int(p['seed'])}
            notes.append(headline('y rotated along each chromosome\'s objects, x fixed', spatial['draws'], kind, p='spearman_p'))
            facts.update(permutation='circular shift of y along each chromosome\'s objects (whole objects moved)',
                         bootstrap_blocks=kind, permutations=spatial['draws'], seed=spatial['seed'])
        else:
            notes.append('no position-preserving permutation test: the objects have no chrom and start in x (or some lack them); give x with '
                         'chrom and start columns (keys chrom, start, end) for p_perm and the block-bootstrap interval')
    else:
        notes.append('permutation=none: no circular-shift p or block interval; p counts objects as independent')
    table = associate(frame, by, names, strata, residual, covariate, int(p['bootstrap_reps']), int(p['bootstrap_seed']),
                      float(p['interval_tail']), spatial)
    table.to_csv(out / 'associations.tsv', sep='\t', index=False)
    summary = table[table.scope.eq('all')]
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    tables = {'summary': out / 'summary.tsv', 'associations': out / 'associations.tsv'}
    q = p.get('quantile_contrast_cut')
    if q is not None:
        if not 0 < float(q) < 0.5:
            raise ValueError(f'quantile_contrast_cut {q} must lie between 0 and 0.5')
        quantile_contrast(frame, by, names, float(q)).to_csv(out / 'contrast.tsv', sep='\t', index=False)
        tables['contrast'] = out / 'contrast.tsv'
    facts.update(keys=keys, by=by, resampling=('objects with replacement within each line\'s set (a stratum within '
                                               'itself); residuals recomputed in every resample; percentile interval'),
                 p_value='t distribution, n - 2 - n_controls degrees of freedom, objects taken as independent',
                 seconds=timer.seconds())
    notes += [f'{r.scope} {r.stratum}: {r.not_evaluable}'.replace('  ', ' ') for r in table.itertuples() if r.not_evaluable]
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

"""feature_association: how two per-object quantities go together across the same objects (loops, domains, bins,
genes): Spearman rho (main) and Pearson r with n, two-sided t p and a percentile object-bootstrap interval; the same
within strata of a column, after removing a column's category means, and after removing a linear covariate; optionally
the top and bottom quantiles of x compared on y.

Inputs: x (a table; a per-sample result is stacked with sample and condition columns); y (optional: a second table
joined to x by keys and by; omitted = both columns from x). Params: x_column, y_column, x_name, y_name, keys, by,
reference_condition, strata, strata_sign, residual_strata, residual_covariate, bootstrap_reps, bootstrap_seed,
interval_tail, quantile_contrast_cut.

Steps:
- pairs: one row per object and by-group with both quantities finite; objects in only one table are counted missing;
- spearman = Pearson r of the average ranks (of the residuals on residual lines); p by the t distribution with
  n - 2 - n_controls degrees of freedom (n_controls = categories - 1, or 1 for a covariate), objects independent;
- interval: percentile interval of bootstrap_reps resamples of the line's objects with replacement (residuals
  recomputed in each), numpy default_rng(bootstrap_seed), draws in chunks of 2,000,000 // n so the same objects and
  seed give the same draws; a resample with a constant quantity is dropped (bootstrap_valid counts the rest);
- strata by sign: '<col> > 0', '<col> < 0', '<col> = 0'; a missing stratum value is in no stratum;
- quantile contrast: cuts at the linear quantiles q and 1 - q of x over complete pairs, objects strictly beyond each cut
  (ties at a cut excluded); y binary (all 0/1): fractions and two-sided Fisher exact; else Mann-Whitney U two-sided,
  auc = U / (n_top n_bottom). With baseline_column, the same two groups within baseline_strata quantile strata of the
  starting value (cut on every object with x, y and a starting value), pooled over the strata where both groups have
  objects: Mantel-Haenszel odds ratio, Robins-Breslow-Greenland interval and the CMH test with continuity correction
  (as R mantelhaen.test), or for a numeric y the pooled AUC (sum of U over the sum of n_top n_bottom) with the summed
  within-stratum rank sums (tie-corrected normal approximation), the same weights; contrast_strata.tsv gives each
  stratum. With x on the change's other scale, the same contrast on it (line other_scale).
Other scale: when x is object_change's change on one scale and holds the other (change_difference and
change_log2_ratio; for change and abs_change the scale is change_scale), the pooled line again with x on the other
scale (its absolute value for abs_ columns): spearman_other_scale, its intervals and p_perm (scope other_scale).
Spatial reading (_spatial.py; permutation=circular_shift, on every line when x has chrom and start): p_perm =
Spearman rho against permutations circular shifts of y along each chromosome's objects (the objects with both values,
in genome order; y moved by whole objects, x fixed; on a residual line y's residual is moved), and
spearman_block_low/high = the 95 % interval of rho from resampling chromosome arms (bootstrap_blocks; residuals refitted
in each draw with the multiplicities as weights; none when more than 2.5 % of the draws have no rho, as a 0/1 y with its
ones on one or two arms: the draws left all hold them; block_draws_valid counts the draws with a rho). Pearson r on the
same shifts and draws: p_perm_pearson, pearson_block_low/high. Seeded by seed."""

import numpy as np
import pandas as pd
from scipy import stats

from _hic import Timer, read_job, write_result
from _spatial import arm_blocks, block_weights, headline, interval, spearman_reading
from _stats import bh

STATS = ['n', 'n_missing', 'n_controls', 'spearman', 'spearman_low', 'spearman_high', 'spearman_p',
         'pearson', 'pearson_low', 'pearson_high', 'pearson_p', 'bootstrap_valid', 'not_evaluable']
SPATIAL = ['spearman_block_low', 'spearman_block_high', 'n_blocks', 'p_perm', 'p_perm_above', 'p_perm_below',
           'perm_rho_mean', 'perm_rho_sd', 'perm_rho_low', 'perm_rho_high', 'perm_draws', 'pearson_block_low',
           'pearson_block_high', 'p_perm_pearson', 'block_draws_valid']
CONTRAST = ['line', 'x', 'x_column', 'y', 'y_column', 'response', 'quantile', 'top_cut', 'bottom_cut', 'n_top',
            'n_bottom', 'n_missing', 'n_middle', 'fraction_top', 'fraction_bottom', 'odds_ratio', 'mean_top',
            'mean_bottom', 'median_top', 'median_bottom', 'U', 'auc', 'p', 'not_evaluable', 'odds_ratio_given_baseline',
            'odds_ratio_given_baseline_low', 'odds_ratio_given_baseline_high', 'auc_given_baseline', 'p_given_baseline',
            'n_baseline_strata', 'n_strata_pooled', 'n_given_baseline', 'n_left_out_given_baseline',
            'not_evaluable_given_baseline']
CONTRAST_STRATA = ['line', 'stratum', 'baseline_low', 'baseline_high', 'n_objects', 'n_top', 'n_bottom', 'pooled',
                   'top_yes', 'bottom_yes', 'odds_ratio', 'U', 'auc']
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
    """A header name, or a 1-based position (digits) for a column with a blank header."""
    name = str(name)
    if name in columns:
        return name
    if name.isdigit() and 1 <= int(name) <= len(columns):
        return list(columns)[int(name) - 1]
    raise ValueError(f'column {name!r} is not in the table (columns: {list(columns)})')


SCALES = {'difference': 'log2_ratio', 'log2_ratio': 'difference'}


def other_scale(x, xc):
    """(other scale, its values aligned with x's rows, note) when x is object_change's change on one scale and carries
    the other (change_difference, change_log2_ratio; change and abs_change read their scale from change_scale), else
    (None, None, ''). An abs_ column reads the absolute value of the other scale too."""
    base, absolute = (xc[4:], True) if xc.startswith('abs_') else (xc, False)
    scale = base[len('change_'):] if base in ('change_difference', 'change_log2_ratio') else None
    if base == 'change' and 'change_scale' in x.columns:
        named = x.change_scale.dropna().astype(str).unique()
        scale = named[0] if len(named) == 1 else None
    if scale not in SCALES or f'change_{SCALES[scale]}' not in x.columns:
        return None, None, ''
    other = SCALES[scale]
    values = pd.to_numeric(x[f'change_{other}'], errors='coerce').to_numpy(float)
    return other, (np.abs(values) if absolute else values), (
        f'x {xc!r} is a change on the {scale} scale; the same line with x on the {other} scale '
        f'({"|change_" + other + "|" if absolute else "change_" + other}, object_change) is spearman_other_scale')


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


def associate(frame, by, names, strata, residual, covariate, reps, seed, tail, spatial=None, baseline=None, span=False):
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
        if baseline:
            have = part._ok & np.isfinite(pd.to_numeric(part._baseline, errors='coerce').to_numpy(float))
            scopes.append(('residual_baseline', baseline, part.index[have], None, '_baseline'))
        if span:
            have = part._ok & np.isfinite(part._logspan.to_numpy(float))
            scopes.append(('residual_span', 'log10 span', part.index[have], None, '_logspan'))
        for scope, stratum, index, group_col, cov_col in scopes:
            sub = frame.loc[index]
            g = pd.factorize(sub[group_col])[0] if group_col else None
            c = sub[cov_col].to_numpy(float) if cov_col else None
            among = part if scope != 'stratum' else part[part._stratum.eq(stratum)]
            stat = one_row(sub._x.to_numpy(float), sub._y.to_numpy(float), g, c, reps, seed, tail)
            if spatial and np.isfinite(stat['spearman']):
                stat.update(spearman_reading(sub._x.to_numpy(float), sub._y.to_numpy(float), sub._chrom.to_numpy(str),
                                             sub._pos.to_numpy(np.int64), sub._block.to_numpy(int), groups=g,
                                             covariate=c, draws=spatial['draws'], seed=spatial['seed'], pearson=True))
                stat['spearman_block_low'], stat['spearman_block_high'] = stat.pop('rho_block_low'), stat.pop('rho_block_high')
            rows.append(dict(head, scope=scope, stratum=stratum, **stat, n_missing=int(len(among) - len(sub))))
    return pd.DataFrame(rows, columns=[*by, 'x', 'x_column', 'y', 'y_column', 'scope', 'stratum', *STATS,
                                       *(SPATIAL if spatial else [])])


def quantile_contrast(frame, by, names, q, lines, k):
    """The objects in the top and bottom quantile q of x compared on y, per by group and per line of x (x as given; x on
    the change's other scale): the raw comparison, and the same two groups within k quantile strata of the starting
    value (_baseline), pooled. Returns (contrast rows, strata rows)."""
    rows, strata_rows = [], []
    for key, part in (frame.groupby(by, sort=False, dropna=False) if by else [((), frame)]):
        key = key if isinstance(key, tuple) else (key,)
        y_all = part._y.to_numpy(float)
        base_all = part._baseline.to_numpy(float) if '_baseline' in part else None
        for line, column in lines:
            x_all = part[column].to_numpy(float)
            finite = np.isfinite(x_all) & np.isfinite(y_all)
            x, y = x_all[finite], y_all[finite]
            lower, upper = np.quantile(x, [q, 1 - q]) if len(x) else (np.nan, np.nan)
            is_top, is_bottom = x > upper, x < lower
            top, bottom = y[is_top], y[is_bottom]
            binary = len(y) > 0 and np.isin(y, [0, 1]).all()
            head = dict(zip(by, key), line=line)
            row = dict(head, **names, response='binary' if binary else 'numeric', quantile=q, top_cut=upper,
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
            if base_all is not None:
                given, per = given_baseline(y, base_all[finite], is_top, is_bottom, k, binary)
                row.update(given)
                strata_rows += [dict(head, **r) for r in per]
            rows.append(row)
    return (pd.DataFrame(rows, columns=[*by, *CONTRAST]),
            pd.DataFrame(strata_rows, columns=[*by, *CONTRAST_STRATA]))


def given_baseline(y, base, is_top, is_bottom, k, binary):
    """The same top and bottom groups within k quantile strata of the starting value, pooled over the strata where both
    groups have objects. The strata are cut on every object of the group with x, y and a starting value (average ranks:
    tied objects share a stratum), not on the two groups alone. 0/1 y: Mantel-Haenszel odds ratio, its 95 % interval
    (Robins, Breslow and Greenland 1986) and the Cochran-Mantel-Haenszel test with R mantelhaen.test's continuity
    correction; numeric y: the pooled AUC (the within-stratum U summed over the within-stratum pairs) and the stratified
    rank sum with the same weights (the within-stratum Wilcoxon statistics summed, normal approximation)."""
    have = np.isfinite(base)
    out = dict(n_baseline_strata=0, n_strata_pooled=0, n_given_baseline=0,
               n_left_out_given_baseline=int(((is_top | is_bottom) & ~have).sum()), not_evaluable_given_baseline='')
    if have.sum() < k:
        out['not_evaluable_given_baseline'] = f'{int(have.sum())} objects with a starting value, fewer than {k} strata'
        out['n_left_out_given_baseline'] = int((is_top | is_bottom).sum())     # none pooled: every object left out
        return out, []
    stratum = np.full(len(y), -1)
    stratum[have] = share_bins_of(base[have], k)
    tables, per = [], []
    for s in range(k):
        inside = stratum == s
        if not inside.any():
            continue
        out['n_baseline_strata'] += 1
        t, b = y[inside & is_top], y[inside & is_bottom]
        both = len(t) > 0 and len(b) > 0
        r = dict(stratum=s + 1, baseline_low=float(base[inside].min()), baseline_high=float(base[inside].max()),
                 n_objects=int(inside.sum()), n_top=len(t), n_bottom=len(b), pooled=both)
        if binary:
            a, c = int(t.sum()), int(b.sum())
            r.update(top_yes=a, bottom_yes=c)
            if both:
                tables.append((a, len(t) - a, c, len(b) - c))
                r['odds_ratio'] = (a * (len(b) - c)) / ((len(t) - a) * c) if (len(t) - a) * c else np.nan
        elif both:
            ranks = stats.rankdata(np.r_[t, b])
            tables.append((ranks, len(t), len(b)))
            u = float(ranks[:len(t)].sum() - len(t) * (len(t) + 1) / 2)
            r.update(U=u, auc=u / (len(t) * len(b)))
        if both:
            out['n_strata_pooled'] += 1
            out['n_given_baseline'] += len(t) + len(b)
        else:
            out['n_left_out_given_baseline'] += len(t) + len(b)
        per.append(r)
    if not tables:
        out['not_evaluable_given_baseline'] = 'no stratum of the starting value holds objects of both groups'
        return out, per
    out.update(mantel_haenszel(tables) if binary else stratified_rank_sum(tables))
    out['not_evaluable_given_baseline'] = out.pop('separation', '')
    return out, per


def mantel_haenszel(tables):
    """{odds_ratio_given_baseline, _low, _high, p_given_baseline, separation} over 2x2 tables (a, b, c, d) = (top yes,
    top no, bottom yes, bottom no), one per stratum: as R mantelhaen.test (2 x 2 x K, exact=FALSE, correct=TRUE). Where
    every pooled stratum separates the groups one way (R gives an odds ratio of Inf or 0), or no stratum holds a
    discordant pair, the odds ratio is empty and `separation` says which; the test is given as R gives it."""
    a, b, c, d = (np.array(v, float) for v in zip(*tables))
    n = a + b + c + d
    R, S = (a * d / n), (b * c / n)
    out = dict(odds_ratio_given_baseline=R.sum() / S.sum() if R.sum() and S.sum() else np.nan,
               odds_ratio_given_baseline_low=np.nan, odds_ratio_given_baseline_high=np.nan,
               separation='' if R.sum() and S.sum() else
               'complete separation toward the top group (R mantelhaen.test: odds ratio Inf): within every pooled '
               'stratum no top object lacks y or no bottom object has it' if R.sum() else
               'complete separation toward the bottom group (R mantelhaen.test: odds ratio 0): within every pooled '
               'stratum no top object has y or no bottom object lacks it' if S.sum() else
               'no pooled stratum holds both a top object and a bottom object that differ in y')
    if R.sum() and S.sum():
        P, Q = (a + d) / n, (b + c) / n
        var = ((P * R).sum() / (2 * R.sum() ** 2) + (P * S + Q * R).sum() / (2 * R.sum() * S.sum())
               + (Q * S).sum() / (2 * S.sum() ** 2))
        z = stats.norm.ppf(0.975) * np.sqrt(var)
        log_or = np.log(out['odds_ratio_given_baseline'])
        out.update(odds_ratio_given_baseline_low=float(np.exp(log_or - z)),
                   odds_ratio_given_baseline_high=float(np.exp(log_or + z)))
    delta = (a - (a + b) * (a + c) / n).sum()
    variance = ((a + b) * (c + d) * (a + c) * (b + d) / (n ** 2 * (n - 1))).sum()
    yates = 0.5 if abs(delta) >= 0.5 else 0.0
    out['p_given_baseline'] = (float(stats.chi2.sf((abs(delta) - yates) ** 2 / variance, 1)) if variance > 0
                               else np.nan)
    return out


def stratified_rank_sum(tables):
    """{auc_given_baseline, p_given_baseline} over strata (ranks of the top then the bottom objects, n_top, n_bottom):
    the pooled AUC (sum of U over the sum of n_top n_bottom) and the sum of the within-stratum rank sums of the top
    group against its null mean, over the root of the summed tie-corrected variances (two-sided normal p). Both weigh a
    stratum by its pairs, so the AUC and the test have one sign."""
    u = pairs = centred = variance = 0.0
    for ranks, m, n in tables:
        u += ranks[:m].sum() - m * (m + 1) / 2
        pairs += m * n
        centred += ranks[:m].sum() - m * (m + n + 1) / 2
        _, ties = np.unique(ranks, return_counts=True)
        N = m + n
        variance += m * n / 12 * ((N + 1) - ((ties ** 3 - ties).sum() / (N * (N - 1)) if N > 1 else 0))
    return dict(auc_given_baseline=u / pairs,
                p_given_baseline=float(2 * stats.norm.sf(abs(centred) / np.sqrt(variance))) if variance > 0 else np.nan)


def share_bins_of(x, k):
    """Quantile bin of each object by x (0 = lowest, k - 1 = highest): average ranks, so tied objects share a bin."""
    r = stats.rankdata(x)
    return np.minimum(k - 1, np.floor((r - 0.5) / len(x) * k)).astype(int)


def shares(x, y, size, k, w=None):
    """(share of y's total in the top and bottom bin of x, the same for size): objects weighted by w (block draws)."""
    w = np.ones(len(x)) if w is None else w
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep]
    size = None if size is None else size[keep]
    if len(x) < k:
        return (np.nan,) * 4
    b = share_bins_of(np.repeat(x, w.astype(int)), k)
    # the bin of each kept object: its first copy's bin (copies of one object have the same x, so the same bin)
    first = np.r_[0, np.cumsum(w.astype(int))[:-1]]
    b = b[first]
    out = []
    for v in (y, size):
        if v is None:
            out += [np.nan, np.nan]
            continue
        total = float((w * v).sum())
        out += ([float((w * v)[b == k - 1].sum()) / total, float((w * v)[b == 0].sum()) / total] if total > 0
                else [np.nan, np.nan])
    return tuple(out)


def count_columns(table, skip=()):
    """Columns of a table that hold counts (non-negative whole numbers, not all 0), for the share reading's hint."""
    out = []
    for c in table.columns:
        if c in skip or c in ('start', 'end', 'chrom'):
            continue
        v = pd.to_numeric(table[c], errors='coerce')
        if v.notna().any() and (v.dropna() >= 0).all() and (v.dropna() == v.dropna().round()).all() and v.max() > 0:
            out.append(str(c))
    return out


def share_reading(part, k, spatial, tail, hint=''):
    """Shares of y (or of the share_column count, `_count`) and of the objects' span in the top and bottom k-quantile
    of x, with an arm-block interval of each difference (the blocks of the spatial reading), for one line (the objects
    with both values). Where y is no count, share_not_evaluable says why and what to give (`hint`)."""
    row = dict(y_share_top=np.nan, y_share_bottom=np.nan, y_share_difference=np.nan, y_share_difference_block_low=np.nan,
               y_share_difference_block_high=np.nan, size_share_top=np.nan, size_share_bottom=np.nan,
               size_share_difference=np.nan, size_share_difference_block_low=np.nan,
               size_share_difference_block_high=np.nan, share_bins=k, share_not_evaluable='')
    if '_count' in part:
        part = part[np.isfinite(part._count.to_numpy(float))]
    x = part._x.to_numpy(float)
    y = part._count.to_numpy(float) if '_count' in part else part._y.to_numpy(float)
    size = part._size.to_numpy(float) if '_size' in part else None
    if (y < 0).any() or (y != np.round(y)).any():
        row['share_not_evaluable'] = (('share_column is not a count' if '_count' in part else
                                       'y is not a count (negative or fractional values: a density, a coverage or a '
                                       'mean)') + ': the share reading adds a count of events over the objects; give '
                                      'share_column=<a count column of y>' + hint)
        return row
    if len(x) < 2 * k:
        row['share_not_evaluable'] = f'too few objects ({len(x)}) for {k} quantile bins'
        return row
    yt, yb, st, sb = shares(x, y, size, k)
    row.update(y_share_top=yt, y_share_bottom=yb, y_share_difference=yt - yb, size_share_top=st, size_share_bottom=sb,
               size_share_difference=st - sb)
    if spatial and '_block' in part:
        dy, ds = [], []
        for w in block_weights(part._block.to_numpy(int), spatial['draws'], spatial['seed']):
            a, b, c, d = shares(x, y, size, k, w)
            dy.append(a - b)
            ds.append(c - d)
        row['y_share_difference_block_low'], row['y_share_difference_block_high'] = interval(dy, tail)
        if size is not None:
            row['size_share_difference_block_low'], row['size_share_difference_block_high'] = interval(ds, tail)
    return row


def with_q(frame, pairs):
    """<p>_q for each (value column, p column) of `pairs` the frame has: the Benjamini-Hochberg q over the rows with a
    value (the rows of one reading, one family), empty unless every such row has its p."""
    frame = frame.copy()
    for col, pc in pairs:
        if col not in frame.columns or pc not in frame.columns:
            continue
        v = pd.to_numeric(frame[col], errors='coerce').to_numpy(float)
        pv = pd.to_numeric(frame[pc], errors='coerce').to_numpy(float)
        idx = [i for i in range(len(frame)) if np.isfinite(v[i])]
        q = [np.nan] * len(frame)
        if idx and all(np.isfinite(pv[i]) for i in idx):
            for i, x in zip(idx, bh([float(pv[i]) for i in idx])['q']):
                q[i] = x
        frame[f'{pc}_q'] = q
    return frame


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
    # the baseline line: x is a change and x holds the objects' value in the reference condition (object_change's
    # reference_mean); left out when that column is one of the two quantities or already the caller's covariate
    baseline = p.get('baseline_column')
    baseline_note = ''
    if baseline and baseline not in x.columns:
        baseline_note = f'no line given the baseline: x has no column {baseline!r}'
        baseline = None
    elif baseline and (baseline in (xc, covariate) or (same and baseline == yc)):
        baseline_note = f'no line given the baseline: {baseline!r} is ' + ('the residual covariate' if baseline == covariate
                                                                           else 'one of the two quantities')
        baseline = None
    extra = [c for c in dict.fromkeys(c for c in (strata, residual, covariate, baseline) if c) if c not in on]
    for c in extra:
        if c not in x.columns:
            raise ValueError(f'column {c!r} (strata / residual) is not in table x: {list(x.columns)}')
    facts = {}
    left = x[on + extra].assign(_x=pd.to_numeric(x[xc], errors='coerce').to_numpy())
    scale, scale_x, scale_note = other_scale(x, xc)
    if scale:
        left['_x_other'] = scale_x
    if 'chrom' in x.columns and 'start' in x.columns:      # positions for the spatial reading (x's objects)
        left = left.assign(_chrom=x.chrom.astype(str).to_numpy(), _pos=pd.to_numeric(x.start, errors='coerce').to_numpy())
    if 'start' in x.columns and 'end' in x.columns:        # the objects' span, for the size share beside y's share
        left = left.assign(_size=(pd.to_numeric(x.end, errors='coerce') - pd.to_numeric(x.start, errors='coerce')).to_numpy())
    # the count the share reading adds over the objects: y itself, or a count column of y (share_column: the events
    # beside a density per Mb, interval_mark_change n_events beside events_per_mb)
    sc = column_of(y.columns, p['share_column']) if p.get('share_column') else None
    count_of = lambda t: ({'_count': pd.to_numeric(t[sc], errors='coerce').to_numpy()} if sc else {})
    if same:
        frame = left.assign(_y=pd.to_numeric(x[yc], errors='coerce').to_numpy(), **count_of(x))
    else:
        y = respell(x, y)
        frame = left.merge(y[on].assign(_y=pd.to_numeric(y[yc], errors='coerce').to_numpy(), **count_of(y)), on=on,
                           how='outer', validate='one_to_one', indicator=True)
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
    if baseline:
        frame['_baseline'] = pd.to_numeric(frame[baseline], errors='coerce')
    # the line given span: objects of uneven span (domains, intervals); none when every object has one width
    span = '_size' in frame and pd.Series(frame._size).dropna().nunique() > 1 and covariate is None
    if span:
        with np.errstate(divide='ignore', invalid='ignore'):
            frame['_logspan'] = np.where(frame._size > 0, np.log10(frame._size.astype(float)), np.nan)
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
    reps, bseed, tail = int(p['bootstrap_reps']), int(p['bootstrap_seed']), float(p['interval_tail'])
    # VA1: every whole-number column of y in its table order, not guessed by name: which is a count of events (what the
    # share reading adds) and which a rank or a tally the caller knows, the recipe does not. Not cut to a few either: in
    # table order the event counts can come after ranks and tallies (one recorded table had 21, the counts 8th to 13th)
    found = count_columns(y, skip=[*on, yc])
    more = f', +{len(found) - 24} more' if len(found) > 24 else ''
    hint = (f' ({len(found)} whole-number column{"s" if len(found) > 1 else ""} of y, in table order: '
            f'{", ".join(found[:24])}{more}; a count of events is what the share reading adds, a rank or a tally is '
            'not)') if found and not sc else ''
    if sc:
        facts['share_column'] = sc
    table = associate(frame, by, names, strata, residual, covariate, reps, bseed, tail, spatial, baseline, span)
    # x per stratum (a second table of x with a strata column: object_change's strata.tsv): the same line per stratum
    strata_lines = None
    if job['inputs'].get('x_strata'):
        xs = read_input(job['inputs']['x_strata'])
        scol = p.get('x_strata_column') or 'stratum'
        missing = [c for c in [*on, scol, xc] if c not in xs.columns]
        if missing:
            raise ValueError(f'x_strata has no columns {missing} (keys {keys}, by {by}, strata column {scol!r}, x column '
                             f'{xc!r}); columns: {list(xs.columns)}')
        xs = respell(x, xs)
        parts = []
        for st, sub in xs.groupby(scol, sort=True):
            if sub.duplicated(on).any():
                raise ValueError(f'x_strata has several rows for one object in stratum {st!r}: give keys/by that make '
                                 f'{on} unique')
            fs = frame.drop(columns=['_x']).merge(sub[on].assign(_x=pd.to_numeric(sub[xc], errors='coerce').to_numpy()),
                                                  on=on, how='left')
            rows = associate(fs, by, names, None, None, None, reps, bseed, tail, spatial)
            parts.append(rows.assign(scope='x_stratum', stratum=str(st)))
        strata_lines = pd.concat(parts, ignore_index=True) if parts else None
        if strata_lines is not None:
            table = pd.concat([table, strata_lines], ignore_index=True)
        facts.update(x_strata=sorted(str(v) for v in xs[scol].unique()), x_strata_column=scol)
    # the same line with x on the change's other scale (object_change change_difference / change_log2_ratio)
    scale_lines = None
    if scale:
        scale_lines = associate(frame.assign(_x=frame._x_other), by, names, None, None, None, reps, bseed, tail,
                                spatial).assign(scope='other_scale', stratum=scale)
        table = pd.concat([table, scale_lines], ignore_index=True)
    table = pd.concat([with_q(part, (('spearman', 'p_perm'), ('pearson', 'p_perm_pearson')))
                       for _, part in table.groupby('scope', sort=False)]).loc[table.index]
    table.to_csv(out / 'associations.tsv', sep='\t', index=False)
    summary = table[table.scope.eq('all')].copy()
    summary.insert(len(by), 'by_value', ['; '.join(f'{b}={v}' for b, v in zip(by, vals))
                                         for vals in (summary[by].astype(str).itertuples(index=False, name=None) if by
                                                      else [()] * len(summary))])
    stat_cols = ['spearman', 'spearman_low', 'spearman_high', 'spearman_block_low', 'spearman_block_high', 'p_perm']

    def same_group(rows, r):
        hit = rows
        for b in by:
            hit = hit[hit[b].astype(str).eq(str(r[b]))]
        return hit

    extra_rows = []
    for _, r in summary.iterrows():
        add = {}
        if baseline:
            g = same_group(table[table.scope.eq('residual_baseline')], r)
            for c in stat_cols:
                name = c.replace('spearman', 'spearman_given_baseline') if c != 'p_perm' else 'p_perm_given_baseline'
                add[name] = g[c].iloc[0] if len(g) and c in g else np.nan
        if span:
            g = same_group(table[table.scope.eq('residual_span')], r)
            for c in stat_cols:
                name = c.replace('spearman', 'spearman_given_span') if c != 'p_perm' else 'p_perm_given_span'
                add[name] = g[c].iloc[0] if len(g) and c in g else np.nan
        if scale_lines is not None:
            g = same_group(scale_lines, r)
            add['other_scale'] = scale
            for c in stat_cols:
                name = c.replace('spearman', 'spearman_other_scale') if c != 'p_perm' else 'p_perm_other_scale'
                add[name] = g[c].iloc[0] if len(g) and c in g else np.nan
            add['n_other_scale'] = int(g.n.iloc[0]) if len(g) else 0
        if strata_lines is not None:
            g = same_group(strata_lines, r)
            g = g[np.isfinite(pd.to_numeric(g.spearman, errors='coerce'))]
            add['n_x_strata'] = int(len(g))
            for end, pick in (('min', g.spearman.idxmin() if len(g) else None), ('max', g.spearman.idxmax() if len(g) else None)):
                add[f'stratum_{end}'] = str(g.loc[pick, 'stratum']) if pick is not None else ''
                for c in stat_cols[:5]:
                    add[c.replace('spearman', f'spearman_stratum_{end}')] = g.loc[pick, c] if pick is not None and c in g else np.nan
        k = int(p.get('share_bins') or 0)
        if k:
            part = frame[np.isfinite(frame._x.to_numpy(float)) & np.isfinite(frame._y.to_numpy(float))]
            for b in by:
                part = part[part[b].astype(str).eq(str(r[b]))]
            add.update(share_reading(part, k, spatial, tail, hint))
        extra_rows.append(add)
    if extra_rows and any(extra_rows):
        summary = pd.concat([summary.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)
    summary = with_q(summary, (('spearman_given_baseline', 'p_perm_given_baseline'),
                               ('spearman_other_scale', 'p_perm_other_scale'),
                               ('spearman_given_span', 'p_perm_given_span')))
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    tables = {'summary': out / 'summary.tsv', 'associations': out / 'associations.tsv'}
    q = p.get('quantile_contrast_cut')
    if q is not None:
        if not 0 < float(q) < 0.5:
            raise ValueError(f'quantile_contrast_cut {q} must lie between 0 and 0.5')
        lines = [('x', '_x')] + ([('other_scale', '_x_other')] if scale else [])
        k = int(p.get('baseline_strata') or 5)
        contrast, strata_table = quantile_contrast(frame, by, names, float(q), lines, k)
        contrast.to_csv(out / 'contrast.tsv', sep='\t', index=False)
        tables['contrast'] = out / 'contrast.tsv'
        if baseline:
            strata_table.to_csv(out / 'contrast_strata.tsv', sep='\t', index=False)
            tables['contrast_strata'] = out / 'contrast_strata.tsv'
            facts['baseline_strata'] = k
            notes.append(f'contrast given the baseline: the same top and bottom groups within {k} quantile strata of '
                         f'{baseline}, pooled over the strata where both groups have objects (contrast_strata.tsv: '
                         'each stratum)')
    facts.update(keys=keys, by=by, resampling=('objects with replacement within each line\'s set (a stratum within '
                                               'itself); residuals recomputed in every resample; percentile interval'),
                 p_value='t distribution, n - 2 - n_controls degrees of freedom, objects taken as independent',
                 seconds=timer.seconds())
    if baseline:
        facts['baseline_column'] = baseline
        notes.append(f'given the baseline: x and y each less a least-squares line on {baseline} (the objects\' value in '
                     'the reference condition), then Spearman of the residuals (spearman_given_baseline)')
    elif baseline_note:
        notes.append(baseline_note)
        facts['not_read'] = {'baseline_column': baseline_note.split(': ', 1)[1] + (
            " (object_change's values table has it)" if p.get('baseline_column') == 'reference_mean' and
            'has no column' in baseline_note else '')}
    if scale:
        facts['other_scale'] = scale
        notes.append(scale_note)
    if span:
        notes.append('given span: x and y each less a least-squares line on log10 of the objects\' span (end - start), '
                     'then Spearman of the residuals (spearman_given_span)')
    if p.get('share_bins'):
        facts['share_bins'] = int(p['share_bins'])
        notes += sorted({f'shares: {t}' for t in summary.get('share_not_evaluable', pd.Series(dtype=str)).fillna('') if t})
    notes += [f'{r.scope} {r.stratum}: {r.not_evaluable}'.replace('  ', ' ') for r in table.itertuples() if r.not_evaluable]
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

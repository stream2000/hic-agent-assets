"""feature_association's quantile contrast given the starting value (baseline_column), on synthetic objects whose change
falls with the starting value and whose y rises with it: the raw top-against-bottom odds ratio is above 1, the same two
groups within quintiles of the starting value near 1. Compared with R:
- 0/1 y: the pooled odds ratio, its interval and p against R stats mantelhaen.test (2 x 2 x K, correct = TRUE) on the
  strata cut here by hand (average ranks of the starting value over every object with x, y and a starting value);
- numeric y: the pooled AUC and the stratified rank-sum p against a hand computation in R (rank() within each stratum,
  the rank sums of the top group summed, tie-corrected variance, normal p);
- a difference that falls steeply with the starting value leaves the bottom group out of the low strata: those strata
  are not pooled and their objects are counted;
- the other_scale line cuts its groups on the change's other scale (change_log2_ratio);
- with no starting-value column there is no value given the baseline and no strata table;
- groups separated completely in every stratum (R: odds ratio Inf or 0) leave the odds ratio empty with the side
  named and R's p; fewer objects with a starting value than strata leave every object of the two groups out.
The rows of cases.yaml (feature_association_contrast/*) archive the recipe's outputs on the files this script writes
into its folder (tests/data/feature_association_contrast/)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fixture import job, parameters  # noqa: E402


def objects(n=600, seed=5):
    rng = np.random.default_rng(seed)
    chrom = np.repeat(['chr1', 'chr2', 'chr3', 'chr4'], n // 4)
    start = np.tile(np.arange(n // 4) * 1_000_000, 4)
    base = np.exp(rng.normal(scale=0.5, size=n))                 # the starting value (positive: a log2 ratio exists)
    fold = np.exp(rng.normal(scale=0.3, size=n))
    # the difference falls with the starting value (objects that start high lose more); the log2 ratio does not
    difference = base * (fold - 1) - 0.8 * (base - 1)
    # y rises with the starting value only (a planted confounder of the difference); no link to the fold itself
    p_yes = 1 / (1 + np.exp(-2.5 * (np.log(base))))
    return pd.DataFrame({'chrom': chrom, 'start': start, 'end': start + 500_000, 'reference_mean': base,
                         'change': difference, 'change_difference': difference, 'change_log2_ratio': np.log2(fold),
                         'change_scale': 'difference', 'peak': (rng.random(n) < p_yes).astype(int),
                         'signal': np.log(base) + rng.normal(scale=0.5, size=n)})


def strata_by_hand(x, y, base, q, k):
    """(top mask, bottom mask, stratum of every object or -1) as the recipe defines them, written again here."""
    finite = np.isfinite(x) & np.isfinite(y)
    lo, hi = np.quantile(x[finite], [q, 1 - q])
    top, bottom = finite & (x > hi), finite & (x < lo)
    have = finite & np.isfinite(base)
    stratum = np.full(len(x), -1)
    r = stats.rankdata(base[have])
    stratum[have] = np.minimum(k - 1, np.floor((r - 0.5) / have.sum() * k)).astype(int)
    return top, bottom, stratum


def r_mantelhaen(tables):
    cells = ', '.join(f'{a}, {c}, {b}, {d}' for a, b, c, d in tables)      # column-major: [top/bottom, yes/no, stratum]
    code = (f'x <- array(c({cells}), c(2, 2, {len(tables)})); t <- mantelhaen.test(x, correct = TRUE); '
            'cat(t$estimate, t$conf.int, t$p.value)')
    out = subprocess.run(['Rscript', '-e', code], capture_output=True, text=True, check=True).stdout.split()
    return [float(v) for v in out]


def r_stratified_rank_sum(y, group, stratum):
    vec = lambda v: 'c(' + ', '.join(repr(float(a)) for a in v) + ')'
    code = (f'y <- {vec(y)}; g <- {vec(group)}; s <- {vec(stratum)}; U <- 0; P <- 0; D <- 0; V <- 0\n'
            'for (k in unique(s)) { i <- s == k; m <- sum(g[i] == 1); n <- sum(g[i] == 0)\n'
            '  if (m == 0 || n == 0) next\n'
            '  r <- rank(y[i]); W <- sum(r[g[i] == 1]); N <- m + n; t <- table(r)\n'
            '  U <- U + W - m * (m + 1) / 2; P <- P + m * n; D <- D + W - m * (N + 1) / 2\n'
            '  V <- V + m * n / 12 * ((N + 1) - sum(t^3 - t) / (N * (N - 1))) }\n'
            'cat(U / P, 2 * pnorm(-abs(D / sqrt(V))))')
    out = subprocess.run(['Rscript', '-e', code], capture_output=True, text=True, check=True).stdout.split()
    return [float(v) for v in out]


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__import__('tempfile').mkdtemp())
    x = objects()
    xp = root / 'x.tsv'
    root.mkdir(parents=True, exist_ok=True)
    x.to_csv(xp, sep='\t', index=False)
    q, k = 0.2, 5
    base_params = dict(x_column='change', bootstrap_reps=0, permutations=0, permutation='none', share_bins=0,
                       quantile_contrast_cut=q)

    # 0/1 y: the raw odds ratio follows the starting value, the pooled one does not; R mantelhaen.test agrees
    res = job(root / 'binary', 'feature_association.py', {'x': str(xp)},
              parameters('feature_association', y_column='peak', **base_params))
    c = pd.read_csv(res['tables']['contrast'], sep='\t').set_index('line')
    st = pd.read_csv(res['tables']['contrast_strata'], sep='\t')
    assert list(c.index) == ['x', 'other_scale'] and res['facts']['other_scale'] == 'log2_ratio', c
    row = c.loc['x']
    assert row.response == 'binary' and row.odds_ratio < 0.67, row.odds_ratio
    xv, yv, bv = (x[col].to_numpy(float) for col in ('change', 'peak', 'reference_mean'))
    top, bottom, stratum = strata_by_hand(xv, yv, bv, q, k)
    tables = []
    for s in range(k):
        t, b = yv[top & (stratum == s)], yv[bottom & (stratum == s)]
        if len(t) and len(b):
            tables.append((int(t.sum()), len(t) - int(t.sum()), int(b.sum()), len(b) - int(b.sum())))
    est, low, high, p = r_mantelhaen(tables)
    got = row[['odds_ratio_given_baseline', 'odds_ratio_given_baseline_low', 'odds_ratio_given_baseline_high',
               'p_given_baseline']].to_numpy(float)
    assert np.allclose(got, [est, low, high, p], rtol=1e-6), (got, (est, low, high, p))
    assert abs(np.log(est)) < abs(np.log(row.odds_ratio)) / 2, (est, row.odds_ratio)
    assert row.n_strata_pooled == len(tables) and row.n_baseline_strata == k, row
    assert row.n_given_baseline + row.n_left_out_given_baseline == row.n_top + row.n_bottom, row
    mine = st[st.line.eq('x') & st.pooled]
    assert [tuple(v) for v in mine[['top_yes', 'n_top', 'bottom_yes', 'n_bottom']].to_numpy(int)] == \
        [(a, a + b, cc, cc + d) for a, b, cc, d in tables]
    # the other scale (a log2 ratio) does not follow the starting value: its raw and pooled odds ratios stay near 1
    other = c.loc['other_scale']
    assert other.n_strata_pooled == k and abs(np.log(other.odds_ratio)) < 0.7, other
    print(f'binary: raw OR {row.odds_ratio:.3f}, pooled {est:.4f} ({low:.4f}-{high:.4f}), p {p:.4g}; '
          f'{int(row.n_strata_pooled)} of {k} strata pooled; other scale {other.odds_ratio:.3f} / '
          f'{other.odds_ratio_given_baseline:.3f}')

    # numeric y: pooled AUC and the stratified rank sum with its weights, against R
    res = job(root / 'numeric', 'feature_association.py', {'x': str(xp)},
              parameters('feature_association', y_column='signal', **base_params))
    row = pd.read_csv(res['tables']['contrast'], sep='\t').set_index('line').loc['x']
    yv = x.signal.to_numpy(float)
    keep = (top | bottom) & (stratum >= 0)
    auc, p = r_stratified_rank_sum(yv[keep], top[keep].astype(int), stratum[keep])
    assert row.response == 'numeric' and row.auc < 0.4, row.auc
    assert np.allclose([row.auc_given_baseline, row.p_given_baseline], [auc, p], rtol=1e-6), (row, auc, p)
    assert np.sign(row.auc_given_baseline - 0.5) == np.sign(stats.norm.isf(row.p_given_baseline / 2)) or \
        row.p_given_baseline > 0.05
    print(f'numeric: raw AUC {row.auc:.3f}, pooled {auc:.4f}, p {p:.4g}')

    # a difference that falls steeply with the starting value: no bottom-group object in the low strata
    steep = x.assign(change=x.change - 3 * x.reference_mean)  # a bottom group of high starting values only
    sp = root / 'steep.tsv'
    steep.to_csv(sp, sep='\t', index=False)
    res = job(root / 'steep', 'feature_association.py', {'x': str(sp)},
              parameters('feature_association', y_column='peak', **base_params))
    row = pd.read_csv(res['tables']['contrast'], sep='\t').set_index('line').loc['x']
    st = pd.read_csv(res['tables']['contrast_strata'], sep='\t')
    first = st[st.line.eq('x')].iloc[0]
    assert first.n_bottom == 0 and not first.pooled, first
    assert row.n_strata_pooled == 0 and np.isnan(row.odds_ratio_given_baseline), row
    assert row.not_evaluable_given_baseline == 'no stratum of the starting value holds objects of both groups', row
    assert row.n_left_out_given_baseline == row.n_top + row.n_bottom, row
    print(f'steep: {int(row.n_strata_pooled)} of {k} strata pooled, {int(row.n_left_out_given_baseline)} objects left out')

    # no starting value: no value given the baseline, no strata table
    nb = root / 'x_nobase.tsv'
    x.drop(columns='reference_mean').to_csv(nb, sep='\t', index=False)
    res = job(root / 'nobase', 'feature_association.py', {'x': str(nb)},
              parameters('feature_association', y_column='peak', **base_params))
    c = pd.read_csv(res['tables']['contrast'], sep='\t')
    assert c.odds_ratio_given_baseline.isna().all() and 'contrast_strata' not in res['tables'], c
    # complete separation in every pooled stratum: R gives Inf and a p; the recipe leaves the odds ratio empty, says
    # which way, and gives R's p. Fewer objects with a starting value than strata: every object of the groups is left out
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'recipes'))
    import feature_association as fa
    sep = [(2, 0, 0, 2), (2, 0, 0, 2)]
    est, _, _, p = r_mantelhaen(sep)
    got = fa.mantel_haenszel(sep)
    assert np.isinf(est) and np.isnan(got['odds_ratio_given_baseline']), (est, got)
    assert got['separation'].startswith('complete separation toward the top group'), got
    assert np.isclose(got['p_given_baseline'], p, rtol=1e-6), (got, p)
    flip = [(0, 2, 2, 0), (0, 2, 2, 0)]
    assert fa.mantel_haenszel(flip)['separation'].startswith('complete separation toward the bottom group')
    assert np.isclose(r_mantelhaen(flip)[0], 0) and np.isclose(fa.mantel_haenszel(flip)['p_given_baseline'], p, rtol=1e-6)
    few, per = fa.given_baseline(np.array([1., 0, 1, 0]), np.array([1., 2, 3, 4]), np.array([1, 1, 0, 0], bool),
                                 np.array([0, 0, 1, 1], bool), 5, True)
    assert few['n_given_baseline'] == 0 and few['n_left_out_given_baseline'] == 4 and not per, few
    print(f'separation: R odds ratio {est}, p {p:.6g}; recipe empty, same p; 4 objects in 5 strata: all 4 left out')
    print('ok: contrast given the baseline (mantelhaen.test, stratified rank sum), strata left out, other scale')


if __name__ == '__main__':
    main()

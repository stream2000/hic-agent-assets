"""feature_association's readings beside the pooled rank correlation, on synthetic objects where each fork is built to
differ from it: the line given the baseline (x a change that follows the objects' reference value, y following that
value too), the line per x stratum (two strata with opposite associations), the share of y per quantile of x next to
the share of the objects' span, and the by column carried into the summary."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fixture import job, parameters  # noqa: E402


def objects(n=400, seed=3):
    rng = np.random.default_rng(seed)
    chrom = np.repeat(['chr1', 'chr2', 'chr3', 'chr4'], n // 4)
    start = np.tile(np.arange(n // 4) * 1_000_000, 4)
    span = rng.integers(200_000, 900_000, n)
    base = rng.normal(size=n)                       # the reference value of each object
    # the change follows the baseline strongly; y follows the baseline, and goes against the change once it is held fixed
    noise = rng.normal(size=n)
    change = 2.0 * base + noise
    y = base - 0.8 * noise + 0.2 * rng.normal(size=n)
    return pd.DataFrame({'chrom': chrom, 'start': start, 'end': start + span, 'reference_mean': base, 'change': change,
                         'feature': y, 'condition': 'B'})


def main():
    root = Path(tempfile.mkdtemp())
    x = objects()
    xp = root / 'x.tsv'
    x.to_csv(xp, sep='\t', index=False)
    params = parameters('feature_association', x_column='change', y_column='feature', bootstrap_reps=200,
                        permutations=200)
    res = job(root / 'base', 'feature_association.py', {'x': str(xp)}, params)
    s = pd.read_csv(res['tables']['summary'], sep='\t')
    assert len(s) == 1, s
    rho, given = float(s.spearman.iloc[0]), float(s.spearman_given_baseline.iloc[0])
    assert rho > 0.2 and given < -0.2, (rho, given)
    for c in ('spearman_given_baseline_block_low', 'spearman_given_baseline_block_high', 'p_perm_given_baseline'):
        assert np.isfinite(s[c].iloc[0]), c
    assert s.spearman_given_baseline_block_high.iloc[0] < 0
    a = pd.read_csv(res['tables']['associations'], sep='\t')
    assert set(a.scope) == {'all', 'residual_baseline', 'residual_span'}, set(a.scope)
    assert 'spearman_other_scale' not in s.columns       # x carries no second scale: no such line

    # x object_change's change on one scale with the other beside it: the pooled line again on the other scale (the
    # absolute values for an abs_ column); y follows the ratio, so the two scales differ
    from scipy import stats
    rng = np.random.default_rng(11)
    start = np.exp(rng.normal(scale=2.0, size=len(x)))
    fold = np.exp(rng.normal(scale=0.2, size=len(x)))
    scaled = x.assign(reference_mean=start, change_difference=start * fold - start, change_log2_ratio=np.log2(fold),
                      change_scale='difference', feature=np.log2(fold) + rng.normal(scale=0.1, size=len(x)))
    scaled = scaled.assign(change=scaled.change_difference, abs_change=scaled.change_difference.abs())
    sp_ = root / 'scaled.tsv'
    scaled.to_csv(sp_, sep='\t', index=False)
    got = {}
    for col, other in (('change', scaled.change_log2_ratio), ('abs_change', scaled.change_log2_ratio.abs()),
                       ('change_log2_ratio', scaled.change_difference)):
        res = job(root / f'scale_{col}', 'feature_association.py', {'x': str(sp_)}, {**params, 'x_column': col})
        s7 = pd.read_csv(res['tables']['summary'], sep='\t').iloc[0]
        want = stats.spearmanr(other, scaled.feature).statistic
        assert np.isclose(s7.spearman_other_scale, want), (col, s7.spearman_other_scale, want)
        assert s7.other_scale == ('difference' if col == 'change_log2_ratio' else 'log2_ratio'), s7.other_scale
        assert np.isfinite(s7.p_perm_other_scale) and np.isfinite(s7.spearman_other_scale_block_low)
        assert np.isclose(s7.spearman, stats.spearmanr(scaled[col], scaled.feature).statistic)
        got[col] = s7
    assert got['change'].spearman_other_scale > got['change'].spearman + 0.1, got['change'][['spearman', 'spearman_other_scale']]

    # no baseline column, or the baseline is the caller's covariate: no such line
    res = job(root / 'nobase', 'feature_association.py', {'x': str(xp)},
              {**params, 'residual_covariate': 'reference_mean'})
    s2 = pd.read_csv(res['tables']['summary'], sep='\t')
    assert 'spearman_given_baseline' not in s2.columns
    # x without the baseline column: the job says the decision was not read and what adds it (Choices prints it)
    xn = root / 'x_nobase.tsv'
    x.drop(columns='reference_mean').to_csv(xn, sep='\t', index=False)
    res = job(root / 'nocol', 'feature_association.py', {'x': str(xn)}, params)
    said = res['facts']['not_read']['baseline_column']
    assert "x has no column 'reference_mean'" in said and 'object_change' in said, said
    assert 'not_read' not in job(root / 'base2', 'feature_association.py', {'x': str(xp)}, params)['facts']

    # x per stratum: one stratum with the pooled sign, the other against it
    rng = np.random.default_rng(5)
    st = pd.concat([x.assign(stratum='E1', change=x.feature * 2 + rng.normal(size=len(x)) * 0.3),
                    x.assign(stratum='E2', change=-x.feature * 2 + rng.normal(size=len(x)) * 0.3)])
    sp = root / 'strata.tsv'
    st.to_csv(sp, sep='\t', index=False)
    res = job(root / 'strata', 'feature_association.py', {'x': str(xp), 'x_strata': str(sp)}, params)
    s3 = pd.read_csv(res['tables']['summary'], sep='\t')
    assert s3.stratum_min.iloc[0] == 'E2' and s3.stratum_max.iloc[0] == 'E1', s3[['stratum_min', 'stratum_max']]
    assert s3.spearman_stratum_min.iloc[0] < -0.5 < 0.5 < s3.spearman_stratum_max.iloc[0]
    assert np.isfinite(s3.spearman_stratum_min_block_high.iloc[0]) and int(s3.n_x_strata.iloc[0]) == 2
    a3 = pd.read_csv(res['tables']['associations'], sep='\t')
    assert sorted(a3[a3.scope.eq('x_stratum')].stratum) == ['E1', 'E2']

    # shares: y a count that follows the span only; x follows the span too -> the top quintile holds more of y and
    # more of the span alike
    n = len(x)
    span = (x.end - x.start).to_numpy(float)
    cnt = rng.poisson(span / 1e5)
    xs = x.assign(change=span + rng.normal(scale=1e5, size=n), feature=cnt)
    cp = root / 'counts.tsv'
    xs.to_csv(cp, sep='\t', index=False)
    res = job(root / 'shares', 'feature_association.py', {'x': str(cp)}, {**params, 'baseline_column': None})
    s4 = pd.read_csv(res['tables']['summary'], sep='\t')
    assert int(s4.share_bins.iloc[0]) == 5
    assert s4.y_share_difference.iloc[0] > 0.1 and s4.size_share_difference.iloc[0] > 0.1, s4.filter(like='share')
    assert abs(s4.y_share_top.iloc[0] - s4.size_share_top.iloc[0]) < 0.05
    assert s4.spearman.iloc[0] > 0.3 and s4.spearman_given_span.iloc[0] < s4.spearman.iloc[0] - 0.3, \
        s4[['spearman', 'spearman_given_span']]
    assert s4.y_share_difference_block_low.iloc[0] <= s4.y_share_difference.iloc[0] <= s4.y_share_difference_block_high.iloc[0]
    # negative y: no share
    res = job(root / 'neg', 'feature_association.py', {'x': str(xp)}, {**params, 'baseline_column': None})
    s5 = pd.read_csv(res['tables']['summary'], sep='\t')
    assert np.isnan(s5.y_share_difference.iloc[0]) and 'not a count' in str(s5.share_not_evaluable.iloc[0])
    # VA1: with no whole-number column in y the hint names none; with some, it names them in the table's order (not
    # guessed by name: a rank and an event count both qualify, which one counts events the caller says)
    assert 'whole-number columns' not in str(s5.share_not_evaluable.iloc[0]), s5.share_not_evaluable.iloc[0]
    ints = x.assign(zz_rank=np.arange(len(x)) % 7 + 1, feature_n_events=np.arange(len(x)) % 3)
    ip = root / 'ints.tsv'
    ints.to_csv(ip, sep='\t', index=False)
    res = job(root / 'ints', 'feature_association.py', {'x': str(ip)}, {**params, 'baseline_column': None})
    why = str(pd.read_csv(res['tables']['summary'], sep='\t').share_not_evaluable.iloc[0])
    assert '2 whole-number columns of y, in table order: zz_rank, feature_n_events;' in why, why
    assert 'a rank or a tally is not' in why, why

    # the by column reaches the summary as by_value
    two = pd.concat([x.assign(culture='a'), x.assign(culture='b', feature=-x.feature)])
    tp = root / 'two.tsv'
    two.to_csv(tp, sep='\t', index=False)
    res = job(root / 'by', 'feature_association.py', {'x': str(tp)}, {**params, 'by': ['culture']})
    s6 = pd.read_csv(res['tables']['summary'], sep='\t')
    assert list(s6.by_value) == ['culture=a', 'culture=b'], list(s6.by_value)
    assert np.sign(s6.spearman_given_baseline).tolist() == [-1, 1], s6.spearman_given_baseline
    print('ok: baseline line, other scale, x strata, shares and by_value')


if __name__ == '__main__':
    main()

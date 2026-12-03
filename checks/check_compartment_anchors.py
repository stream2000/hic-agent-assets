"""compartment_eigenvector anchors and the one-sided gate, on a synthetic map whose cis contacts carry a coarse
block pattern (the trend) stronger than the A/B pattern (E1 is the trend, E2 the pattern) and whose trans contacts carry only the pattern:
- axis=gc, with a GC track that follows the trend more than the pattern, keeps the trend (a GC prior can pick the
  wrong vector); axis=trans takes the pattern by the genome-wide trans eigenvector, signed once over the genome by GC;
  axis=reference takes the vector most like a reference track (the pattern), signed by GC (a reference of the
  other sign picks the same vector and keeps GC's sign; the signed r says they disagree), and records its r;
- trans_anchor under the default axis writes every vector's trans rho beside the GC rho without changing the axis;
- a chromosome whose pattern holds almost every bin on one side is one-sided: axes.tsv minority_share and the
  declared validity problem (its axis is not a checkerboard), with the share in the facts; the other chromosomes are not;
- axis=trans on one chromosome and axis=reference without a track are refused with the reason."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import yaml

from _fixture import SET, job, parameters, result_table
from hicrun.result import declared_problems

root = Path(sys.argv[1])
BIN = 10_000
N = 100
rng = np.random.default_rng(7)


def blocks(n, rng, low=4, high=12):
    """A +1/-1 pattern of alternating blocks of random lengths."""
    out, sign = [], 1
    while len(out) < n:
        out += [sign] * int(rng.integers(low, high))
        sign = -sign
    return np.array(out[:n], float)


# chr1, chr2: trend t (stronger in cis) and pattern s; chr3: one-sided (6 B bins of 100), no trend
pattern = {'chr1': blocks(N, rng), 'chr2': blocks(N, rng), 'chr3': np.r_[np.ones(60), -np.ones(6), np.ones(34)]}
trend = {'chr1': blocks(N, rng, 15, 30), 'chr2': blocks(N, rng, 15, 30), 'chr3': np.zeros(N)}
chroms = list(pattern)
s = np.concatenate([pattern[c] for c in chroms])
t = np.concatenate([trend[c] for c in chroms])
ids = np.repeat(np.arange(len(chroms)), N)
pos = np.tile(np.arange(N), len(chroms))
i, j = np.triu_indices(len(s))
cis = ids[i] == ids[j]
lam = np.where(cis, 400.0 / (np.abs(pos[i] - pos[j]) + 1) * np.exp(0.5 * t[i] * t[j] + 0.25 * s[i] * s[j]),
               6.0 * np.exp(0.6 * s[i] * s[j]))
counts = rng.poisson(lam)
keep = counts > 0
bins = cooler.binnify(pd.Series({c: N * BIN for c in chroms}), BIN)
pixels = pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep], 'count': counts[keep].astype(np.int32)})
cooler.create_cooler(str(root / 'map.cool'), bins, pixels)
clr = cooler.Cooler(str(root / 'map.cool'))
cooler.balance_cooler(clr, ignore_diags=2, store=True)

gc = bins[['chrom', 'start', 'end']].copy()
gc['GC'] = 0.45 + 0.08 * t + 0.03 * s           # GC follows the trend more than the pattern
gc.to_parquet(root / 'gc.parquet', index=False)
refs = {'gc': str(root / 'gc.parquet')}
reference = bins[['chrom', 'start', 'end']].assign(E1=s + rng.normal(0, 0.3, len(s)))
reference.to_csv(root / 'reference.tsv', sep='\t', index=False)


def run(name, inputs=None, **params):
    p = parameters('compartment_eigenvector', chroms='all', resolution=BIN, view='chrom', **params)
    return job(root / name, 'e1.py', {'map': clr.uri, **(inputs or {})}, p, refs)


def axes(result):
    return result_table(result, 'axes').set_index('region')


def follows(result, chrom):
    """Pearson r of the written axis with the planted pattern on one chromosome."""
    e1 = result_table(result, 'e1')
    m = (e1.chrom == chrom).to_numpy() & np.isfinite(e1.E1.to_numpy())
    return float(np.corrcoef(e1.E1.to_numpy()[m], s[(ids == chroms.index(chrom))][m[ids == chroms.index(chrom)]])[0, 1])


record = yaml.safe_load((SET / 'measures' / 'compartment_eigenvector.yaml').read_text())

default = run('default', trans_anchor=True)
a = axes(default)
assert list(a.loc[['chr1', 'chr2'], 'chosen']) == ['E1', 'E1'], a        # E1 is the trend; the default keeps it
assert abs(follows(default, 'chr1')) < 0.5, (follows(default, 'chr1'), a.to_string())  # the trend, not the pattern
for c in ('chr1', 'chr2'):                                                  # trans follows E2 (the pattern), not E1
    assert a.loc[c, 'best_trans_vector'] == 'E2' and abs(a.loc[c, 'trans_rho_E2']) > 0.6 > abs(a.loc[c, 'trans_rho_E1']), a.loc[c]
    assert a.loc[c, 'best_gc_vector'] == 'E1', a.loc[c]                    # GC follows the trend
assert 'trans' in result_table(default, 'e1') and default['facts']['anchor_tracks']['trans']['summed_bins'] == 1
assert default['facts']['trans_sign']['rho_with_orientation_track'] is not None     # the eigensolver's sign, before
e1 = result_table(default, 'e1')                                                    # phasing; as written trans rises
assert e1.trans.corr(e1.GC, method='spearman') > 0                                      # with GC over the genome

by_gc = run('gc', axis='gc')
assert list(axes(by_gc).loc[['chr1', 'chr2'], 'chosen']) == ['E1', 'E1']   # the GC prior keeps the trend here

by_trans = run('trans', axis='trans')
a = axes(by_trans)
assert list(a.loc[['chr1', 'chr2'], 'chosen']) == ['E2', 'E2'], a
for c in ('chr1', 'chr2'):
    assert follows(by_trans, c) > 0.8, (c, follows(by_trans, c))           # the pattern, A on the planted A side
    assert a.loc[c, 'axis_anchor_r'] > 0.6, a.loc[c]
assert any('By the trans track another leading vector is the axis' in n for n in by_trans['notes']), by_trans['notes']
summary = result_table(by_trans, 'summary').iloc[0]
assert summary.axis_anchor_r_median > 0.6 and summary.regions_anchor_fallback == 0, summary

by_ref = run('reference', {'reference_track': str(root / 'reference.tsv')}, axis='reference')
a = axes(by_ref)
assert list(a.loc[['chr1', 'chr2'], 'chosen']) == ['E2', 'E2'], a
for c in ('chr1', 'chr2'):
    assert follows(by_ref, c) > 0.8 and a.loc[c, 'axis_anchor_r'] > 0.8, a.loc[c]
    assert a.loc[c, 'best_reference_vector'] == 'E2' and a.loc[c, 'reference_rho_E2'] > 0.8, a.loc[c]
# two steps: the reference picks the vector, GC signs it. A reference with the opposite sign picks the same vector,
# the axis keeps GC's sign (A on the planted A side), and the signed r says the two disagree
reference.assign(E1=-reference.E1).to_csv(root / 'flipped.tsv', sep='\t', index=False)
flipped = run('flipped', {'reference_track': str(root / 'flipped.tsv')}, axis='reference')
a = axes(flipped)
for c in ('chr1', 'chr2'):
    assert a.loc[c, 'chosen'] == 'E2' and follows(flipped, c) > 0.8 and a.loc[c, 'axis_anchor_r'] < -0.8, a.loc[c]
assert any('sign the axis oppositely' in n for n in flipped['notes']), flipped['notes']

# chr3 has no trans pattern: the trans track ranks its vectors by noise, and axes.tsv shows it (axis_anchor_r small,
# summary axis_anchor_r_min)
assert abs(axes(by_trans).loc['chr3', 'axis_anchor_r']) < 0.3 and summary.axis_anchor_r_min < 0.3, axes(by_trans).loc['chr3']
# the one-sided chromosome: on E1 and on the reference axis chr3's pattern has 6 of 100 bins on one side
for result in (default, by_ref):
    a = axes(result)
    assert bool(a.loc['chr3', 'one_sided']) and abs(a.loc['chr3', 'minority_share'] - 0.06) < 0.03, a.loc['chr3']
    assert not a.loc[['chr1', 'chr2'], 'one_sided'].astype(bool).any(), a
    row = result_table(result, 'summary').iloc[0]
    assert row.regions_one_sided == 1 and abs(row.one_sided_share_min - 0.06) < 0.03, row
    assert row.regions_not_checkerboard == 1 and np.isnan(row.regions_two_block), row    # no two-block cutoff yet
    assert bool(a.loc['chr3', 'not_checkerboard']) and a.loc['chr3', 'n_A_bins'] + a.loc['chr3', 'n_B_bins'] > 90
    found = [f for f in declared_problems(record, result_table(result, 'summary').assign(sample='m').to_dict('records'))
             if f['kind'] == 'validity']
    assert len(found) == 1 and 'one side' in found[0]['means'] and 'one_sided_share_min 0.06' in found[0]['text'], found
    assert found[0]['object'] == 'regions whose axis is not a checkerboard', found
    assert any(x.startswith('chr3 (A 0.9') or x.startswith('chr3 (A 0.0') for x in result['facts']['regions_one_sided'])
assert any('holds almost every bin on one side' in n and 'chr3' in n for n in default['notes'])
# a stricter share leaves it out
lax = run('lax', one_sided_share=0.05)
assert result_table(lax, 'summary').iloc[0].regions_one_sided == 0

# refusals: trans needs two chromosomes, reference needs a track
for name, params, inputs, said in (('one-chrom', {'axis': 'trans', 'chroms': ['chr1']}, None, 'fewer than two chromosomes'),
                                   ('no-ref', {'axis': 'reference'}, None, 'give reference_track=')):
    try:
        p = parameters('compartment_eigenvector', **{'chroms': 'all', 'resolution': BIN, 'view': 'chrom', **params})
        job(root / name, 'e1.py', {'map': clr.uri, **(inputs or {})}, p, refs)
    except ValueError as exc:
        assert said in str(exc), exc
    else:
        raise AssertionError(f'{name} was not refused')
print('ok')

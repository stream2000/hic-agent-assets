"""Chromosome-pair O/E gets block-bootstrap columns; the block sums reproduce the observed pair contacts."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters

root = Path(sys.argv[1])
sizes = pd.Series({f'chr{k}': (20 + 4 * k) * 1_000_000 for k in range(1, 6)})
bins = cooler.binnify(sizes, 1_000_000)
rng = np.random.default_rng(4)
i, j = np.triu_indices(len(bins))
count = rng.poisson(np.where(bins.chrom.to_numpy()[i] == bins.chrom.to_numpy()[j], 200, 5) * rng.gamma(2, 0.5, len(i)))
pixels = pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': count}).query('count > 0')
cooler.create_cooler(str(root / 'map.cool'), bins, pixels, dtypes={'count': np.int32})
p = parameters('chromosome_pair_enrichment', chroms='all', B=20, bootstrap_draws=200, bootstrap_block_bp=4_000_000)
result = job(root / 'job', 'chromosome_pairs.py', {'map': str(root / 'map.cool')}, p)
pairs = pd.read_csv(result['tables']['pairs'], sep='\t')
for column in ('oe_low', 'oe_high', 'log2_oe_se', 'p_enriched', 'p_depleted', 'q_enriched', 'q_depleted', 'p_enriched_half_block',
               'p_enriched_double_block', 'poisson_log2_se', 'se_ratio', 'bootstrap_draws'):
    assert column in pairs, column

# The default expected is quasi-independence; the beside reading is the same pair O/E a product call gives, with an
# interval that holds it, and the model named on every row. The basis sentence gives the share the product expected
# sums to, which is 1 - sum s_i^2 (s_i each chromosome's share of the trans read ends)
assert result['facts']['expected'] == 'quasi_independence'
prod = job(root / 'product', 'chromosome_pairs.py', {'map': str(root / 'map.cool')}, {**p, 'expected': 'product'})
prod_pairs = pd.read_csv(prod['tables']['pairs'], sep='\t')
assert (pairs.other_expected == 'product').all() and (prod_pairs.other_expected == 'quasi_independence').all()
np.testing.assert_allclose(pairs.oe_other_expected, prod_pairs.oe, rtol=1e-9)
np.testing.assert_allclose(prod_pairs.oe_other_expected, pairs.oe, rtol=1e-9)
assert ((pairs.oe_other_expected_low <= pairs.oe_other_expected) & (pairs.oe_other_expected <= pairs.oe_other_expected_high)).mean() > 0.9
shares = pd.concat([prod_pairs.groupby('chrom1')['observed'].sum(), prod_pairs.groupby('chrom2')['observed'].sum()]).groupby(level=0).sum()
shares = shares / shares.sum()
want = 100 * (1 - (shares ** 2).sum())
basis = result['facts']['on_these_data'][0]
assert f'sums to {want:.1f}%' in basis and 'main line reads' in basis, (want, basis)
assert np.isclose(prod_pairs.expected.sum() / prod_pairs.trans_total.iloc[0], 1 - (shares ** 2).sum())
assert 'read on oe_other_expected' in prod['facts']['on_these_data'][0]
assert ((pairs.oe_low <= pairs.oe) & (pairs.oe <= pairs.oe_high)).mean() > 0.9
assert pairs.p_enriched.between(1 / 201 - 1e-12, 1).all() and (pairs.bootstrap_draws == 200).all()
assert (pairs.se_ratio > 1).all()            # gamma-mixed counts are overdispersed
assert result['facts']['bootstrap']['blocks_per_chromosome']['chr1'] == 6
assert any('per-read Poisson' in n for n in result['notes'])
assert (pairs.q_enriched >= pairs.p_enriched - 1e-12).all() and (pairs.q_depleted >= pairs.p_depleted - 1e-12).all()

# Every draw refits the expected model on the reweighted blocks (not only the observed counts).
import _trans as T
scope = list(cooler.Cooler(str(root / 'map.cool')).chromnames)
chrom_of_block, matrix = T.block_counts(cooler.Cooler(str(root / 'map.cool')), scope, 4_000_000)
upper = np.triu_indices(len(scope), 1)
for model in ('product', 'quasi_independence'):
    draws = T.pair_bootstrap(matrix, chrom_of_block, len(scope), model, 1, 7)
    rng = np.random.default_rng(7)
    w = rng.gamma(1.0, 1.0, len(chrom_of_block))
    counts = np.bincount(chrom_of_block, minlength=len(scope))
    for c in range(len(scope)):
        w[chrom_of_block == c] *= counts[c] / w[chrom_of_block == c].sum()
    m = T._chrom_sums(matrix, chrom_of_block, len(scope), w)
    np.fill_diagonal(m, 0)
    refit = m[upper] / T.expected_pairs(m.sum(axis=1), m.sum() / 2, model)[upper]
    base = T._chrom_sums(matrix, chrom_of_block, len(scope))
    np.fill_diagonal(base, 0)
    fixed = m[upper] / T.expected_pairs(base.sum(axis=1), base.sum() / 2, model)[upper]
    np.testing.assert_allclose(draws[0], refit, rtol=1e-12)
    assert not np.allclose(draws[0], fixed, rtol=1e-6)

# The group reading on this data: ten chromosomes, chr1-chr3 prefer each other (the tightest node, the block), chr4
# contacts them nearly as much, the rest are neutral. oe_with_block is each chromosome's mean O/E with the block (a
# member with the other members), its interval comes from the same draws, and the sentence ranks the chromosomes above 1
# and puts the largest step after chr4, holding in the draws.
sizes8 = pd.Series({f'chr{k}': 24_000_000 for k in range(1, 11)})
bins8 = cooler.binnify(sizes8, 1_000_000)
chrom8 = bins8.chrom.str[3:].astype(int).to_numpy()
i, j = np.triu_indices(len(bins8))
a, b = chrom8[i], chrom8[j]
level = np.where(a == b, 200.0, 4.0)
level = np.where((a != b) & (a <= 3) & (b <= 3), 16.0, level)
level = np.where((a != b) & (np.minimum(a, b) <= 3) & (np.maximum(a, b) == 4), 9.0, level)
rng8 = np.random.default_rng(11)
count8 = rng8.poisson(level * rng8.gamma(20, 1 / 20, len(i)))
px8 = pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': count8}).query('count > 0')
cooler.create_cooler(str(root / 'group.cool'), bins8, px8, dtypes={'count': np.int32})
g = job(root / 'group', 'chromosome_pairs.py', {'map': str(root / 'group.cool')}, {**p, 'bootstrap_block_bp': 4_000_000})
blocks = pd.read_csv(g['tables']['blocks'], sep='\t')
assert blocks.block_chroms.iloc[0] == 'chr1,chr2,chr3', blocks.block_chroms.iloc[0]
gp = pd.read_csv(g['tables']['pairs'], sep='\t')
oe8 = {}
for x, y, v in zip(gp.chrom1, gp.chrom2, gp.oe):
    oe8[(x, y)] = oe8[(y, x)] = v
ch = pd.read_csv(g['tables']['chromosomes'], sep='\t').set_index('chrom')
for c in ch.index:
    want = np.mean([oe8[(c, k)] for k in ('chr1', 'chr2', 'chr3') if k != c])
    assert np.isclose(ch.loc[c, 'oe_with_block'], want, rtol=1e-12), c
    assert ch.loc[c, 'oe_with_block_low'] <= ch.loc[c, 'oe_with_block'] <= ch.loc[c, 'oe_with_block_high'], c
group = [t for t in g['facts']['on_these_data'] if t.startswith('the block ')]
assert len(group) == 1 and group[0].startswith('the block chr1, chr2, chr3'), g['facts']['on_these_data']
assert 'with chr4 is the group read off this map: chr4 lies above the largest step' in group[0], group[0]
# five chromosomes give no block (fewer than twice min_block_size): no group sentence
assert not any(t.startswith('the block ') for t in result['facts']['on_these_data'])

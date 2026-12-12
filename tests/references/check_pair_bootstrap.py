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
for column in ('oe_low', 'oe_high', 'log2_oe_se', 'p_enriched', 'p_depleted', 'q_enriched', 'q_depleted', 'poisson_log2_se', 'se_ratio', 'bootstrap_draws'):
    assert column in pairs, column

# Check the fitted margins and the product-model total directly from the observed contacts.
assert result['facts']['expected'] == 'quasi_independence'
prod = job(root / 'product', 'chromosome_pairs.py', {'map': str(root / 'map.cool')}, {**p, 'expected': 'product'})
prod_pairs = pd.read_csv(prod['tables']['pairs'], sep='\t')
assert (pairs.other_expected == 'product').all() and (prod_pairs.other_expected == 'quasi_independence').all()
np.testing.assert_allclose(pairs.oe_other_expected, prod_pairs.oe, rtol=1e-9)
np.testing.assert_allclose(prod_pairs.oe_other_expected, pairs.oe, rtol=1e-9)
assert ((pairs.oe_other_expected_low <= pairs.oe_other_expected) & (pairs.oe_other_expected <= pairs.oe_other_expected_high)).mean() > 0.9
shares = pd.concat([prod_pairs.groupby('chrom1')['observed'].sum(), prod_pairs.groupby('chrom2')['observed'].sum()]).groupby(level=0).sum()
fitted = pd.concat([pairs.groupby('chrom1').expected.sum(), pairs.groupby('chrom2').expected.sum()]).groupby(level=0).sum()
np.testing.assert_allclose(fitted, shares, rtol=1e-9)
shares = shares / shares.sum()
assert np.isclose(prod_pairs.expected.sum() / prod_pairs.trans_total.iloc[0], 1 - (shares ** 2).sum())
assert np.isclose(pairs.expected.sum(), pairs.trans_total.iloc[0])
assert ((pairs.oe_low <= pairs.oe) & (pairs.oe <= pairs.oe_high)).mean() > 0.9
assert pairs.p_enriched.between(1 / 201 - 1e-12, 1).all() and (pairs.bootstrap_draws == 200).all()
assert (pairs.se_ratio > 1).all()            # gamma-mixed counts are overdispersed
assert result['facts']['bootstrap']['blocks_per_chromosome']['chr1'] == 6
assert any('per-read Poisson' in n for n in result['notes'])
assert (pairs.q_enriched >= pairs.p_enriched - 1e-12).all() and (pairs.q_depleted >= pairs.p_depleted - 1e-12).all()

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
assert set(ch.index[ch.in_block == 1]) == {'chr1', 'chr2', 'chr3'}
assert set(ch.index[ch.in_block == 0]) == set(ch.index) - {'chr1', 'chr2', 'chr3'}
assert ch.loc[ch.in_block == 0, 'oe_with_block'].idxmax() == 'chr4'
for c in ch.index:
    want = np.mean([oe8[(c, k)] for k in ('chr1', 'chr2', 'chr3') if k != c])
    assert np.isclose(ch.loc[c, 'oe_with_block'], want, rtol=1e-12), c
    assert ch.loc[c, 'oe_with_block_low'] <= ch.loc[c, 'oe_with_block'] <= ch.loc[c, 'oe_with_block_high'], c
group = [t for t in g['facts']['on_these_data'] if t.startswith('the block ')]
assert len(group) == 1 and group[0].startswith('the block chr1, chr2, chr3'), g['facts']['on_these_data']
assert 'with chr4' in group[0] and 'after chr4' in group[0], group[0]
assert not any('Group boundary varies with block length' in t for t in g['facts']['on_these_data'])
# five chromosomes give no block (fewer than twice min_block_size): no group sentence
assert not any(t.startswith('the block ') for t in result['facts']['on_these_data'])


# Uniform contacts within every 4 Mb and 8 Mb block make their O/E and group invariant to reweighting.
# Every 2 Mb block on chr4 alternates between carrying all of its contacts to the core and carrying none. Its
# contacts to the core can then vary across the chr4/chr5 gap, even though the input pair totals are the same.
level = np.where(a == b, 200, 4)
level = np.where((a != b) & (b <= 3), 16, level)
chr4_to_core = (a <= 3) & (b == 4)
level = np.where(chr4_to_core, 0, level)
level = np.where(chr4_to_core & (j % 4 < 2), 16, level)
sensitive = pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': level}).query('count > 0')
cooler.create_cooler(str(root / 'sensitive.cool'), bins8, sensitive, dtypes={'count': np.int32})
g = job(root / 'sensitive', 'chromosome_pairs.py', {'map': str(root / 'sensitive.cool')}, p)
lines = g['facts']['on_these_data']
group = next(t for t in lines if t.startswith('the block '))
scales = lines[lines.index(group) + 1]
assert 'in rank order' in group and 'with chr4' not in group, lines
assert 'largest step' in scales and 'after chr4' in scales, scales
assert '95% intervals' in scales and all(f'{size} Mb [' in scales for size in (2, 4, 8)), scales
assert 'includes chr4' not in scales, scales

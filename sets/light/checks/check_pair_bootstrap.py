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

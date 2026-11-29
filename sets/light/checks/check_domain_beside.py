"""domain_strength's beside readings from the same job: domain_score per domain and in the summary equals the
domain_score recipe on the same map and domains; pooled_intra_domain_oe is the pixel-weighted mean of the per-domain
O/E (sum of intra_domain_oe x n_valid over sum of n_valid); the main reading is the equal-weight mean, unchanged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import job, parameters, toy

root = Path(sys.argv[1])
clr = toy(root / 'm.cool', chroms=('chr1', 'chr2'))
bed = root / 'domains.bed'
pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr1', 'chr2', 'chr2'], 'start': [0, 6000, 15000, 2000, 9000],
              'end': [6000, 15000, 24000, 9000, 20000]}).to_csv(bed, sep='\t', header=False, index=False)
common = dict(resolution=1000, chroms=['chr1', 'chr2'], view='chrom')
inputs = {'map': str(root / 'm.cool'), 'domains': str(bed)}
job(root / 'strength', 'domain_strength.py', inputs, parameters('domain_strength', **common))
job(root / 'score', 'domain_score.py', inputs, parameters('domain_score', **common))
st = pd.read_csv(root / 'strength/out/domains.tsv', sep='\t')
sc = pd.read_csv(root / 'score/out/domains.tsv', sep='\t')
key = ['chrom', 'start', 'end']
m = st.merge(sc[key + ['domain_score']], on=key, suffixes=('', '_measure'))
assert len(m) == len(st) == len(sc) == 5, (len(st), len(sc))
assert np.allclose(m.domain_score, m.domain_score_measure, rtol=1e-12, atol=0), m
s1 = pd.read_csv(root / 'strength/out/summary.tsv', sep='\t').iloc[0]
s2 = pd.read_csv(root / 'score/out/summary.tsv', sep='\t').iloc[0]
assert np.isclose(s1.domain_score, s2.domain_score, rtol=1e-12), (s1.domain_score, s2.domain_score)
pooled = (st.intra_domain_oe * st.n_valid).sum() / st.n_valid.sum()
assert np.isclose(s1.pooled_intra_domain_oe, pooled, rtol=1e-12), (s1.pooled_intra_domain_oe, pooled)
assert np.isclose(s1.intra_domain_oe, st.intra_domain_oe.mean(), rtol=1e-12)
assert not np.isclose(s1.pooled_intra_domain_oe, s1.intra_domain_oe), 'domains of unequal size should weigh apart'
print('ok', float(s1.intra_domain_oe), float(s1.pooled_intra_domain_oe), float(s1.domain_score))

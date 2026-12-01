"""decay_ratio's distance quantiles equal the cumulative contact-distance curve of the raw cis contacts between
different bins, computed directly from the pixels; its balanced share equals the balanced contacts in the band over the
balanced cis total. Per chromosome, the same within each chromosome."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import BIN, N, job, parameters, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'chr2'), weight=0.5)
band = [2 * BIN, 6 * BIN]
p = parameters('decay_ratio', resolution=BIN, chroms='all', ratio_range=[BIN, 20 * BIN], slope_ranges=[band])
result = job(root / 'job', 'decay_ratio.py', {'map': clr.uri}, p)
summary = pd.read_csv(result['tables']['summary'], sep='\t').iloc[0]
per = pd.read_csv(result['tables']['chroms_quantiles'], sep='\t').set_index('chrom')


def by_distance(chroms, balance):
    out = np.zeros(N)
    for chrom in chroms:
        m = clr.matrix(balance=balance).fetch(chrom)
        for d in range(N):
            out[d] += np.nansum(np.diagonal(m, d))
    return out


def quantile(counts, q):
    d = np.arange(1, N) * BIN
    cum = np.cumsum(counts[1:]) / counts[1:].sum()
    k = int(np.searchsorted(cum, q))
    return d[0] if k == 0 else d[k - 1] + (d[k] - d[k - 1]) * (q - cum[k - 1]) / (cum[k] - cum[k - 1])


raw = by_distance(['chr1', 'chr2'], False)
for q in (0.25, 0.5, 0.75):
    want = quantile(raw, q)
    assert np.isclose(summary[f'distance_q{round(q * 100)}'], want, rtol=1e-12), (q, summary, want)
    assert np.isclose(per.loc['chr1', f'distance_q{round(q * 100)}'], quantile(by_distance(['chr1'], False), q))
bal = by_distance(['chr1', 'chr2'], True)
inside = [d for d in range(N) if band[0] <= d * BIN <= band[1]]
assert np.isclose(summary.balanced_share_1, bal[inside].sum() / bal.sum(), rtol=1e-12), (summary, bal)
assert np.isclose(summary.share_1, raw[inside].sum() / raw.sum(), rtol=1e-12)
print('decay_ratio distance quantiles and balanced share: equal to the direct computation')

"""domain_strength's and adjacent_domain_contacts' one read of each chromosome's pixels (_domains.chrom_blocks): the cis
expected from those pixels (diagonal_expected) equals cooltools expected_cis (balanced.avg, smooth off) per view region,
and the O/E blocks summed from them (block_oe) equal the dense region matrix over cooltools' expected that the recipes
read before (kept here as the reference): on synthetic maps with bad bins (no weight), empty stretches (zeros counted),
diagonals with no expected, nested and edge domains, domains that touch and domains with a gap, ignore_diags 0 to 3,
two view regions on one chromosome, one of them starting inside a bin. Per block the finite pixel count is equal and
the sum agrees to 1e-12; the recipes' domains.tsv and pairs.tsv equal the dense computation.
On a real 10 kb map: the same values; domain_strength 150 s to 46 s, adjacent_domain_contacts 102 s to 39 s.
domain_strength's beside readings from the same job: domain_score per domain and in the summary equals the domain_score
recipe on the same map and domains; pooled_intra_domain_oe is the pixel-weighted mean of the per-domain O/E; the main
reading is the equal-weight mean."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd

from _fixture import job, parameters, toy
from _domains import CisPixels, bin_span, block_oe, diagonal_expected



def expected_curve(exp, region_name, n):
    return exp.loc[exp.region1 == region_name].set_index('dist')['balanced.avg'].reindex(range(n)).to_numpy()


root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
BIN = 1000
rng = np.random.default_rng(5)


def dense(clr, region, weight, ig, e, block):
    """The recipes' former reading: the dense region matrix over the expected at |j - i|, j - i >= ig, finite values."""
    M = clr.matrix(balance=weight).fetch(region)
    (r0, r1), (c0, c1) = block
    i, j = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing='ij')
    d = j - i
    with np.errstate(invalid='ignore', divide='ignore'):
        oe = np.where(d >= ig, M[r0:r1, c0:c1] / e[np.abs(d)], np.nan)
    f = oe[np.isfinite(oe)]
    return float(f.sum()), int(f.size)


sizes = {'chr1': 160 * BIN, 'chr2': 90 * BIN}
bins = cooler.binnify(pd.Series(sizes), BIN)
w = rng.uniform(0.5, 2.0, len(bins))
w[rng.random(len(bins)) < 0.07] = np.nan
bins['weight'] = w
pixels, offset = [], 0
for c, size in sizes.items():
    n = size // BIN
    for i in range(n):
        for j in range(i, min(n, i + 60)):
            if c == 'chr1' and 100 <= i < 112 or rng.random() < 0.3:      # an empty stretch, and scattered zeros
                continue
            pixels.append((offset + i, offset + j, int(rng.integers(1, 40)) + 200 // (1 + j - i)))
    offset += n
cooler.create_cooler(str(root / 'm.cool'), bins, pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count']))
clr = cooler.Cooler(str(root / 'm.cool'))

view = pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr2'], 'start': [0, 80 * BIN + 400, 0],
                     'end': [80 * BIN + 400, 160 * BIN, 90 * BIN], 'name': ['chr1_p', 'chr1_q', 'chr2']})
compared = expected = 0
for ig in (0, 1, 2, 3):
    exp = cooltools.expected_cis(clr, view_df=view, ignore_diags=ig, smooth=False, clr_weight_name='weight')
    for region in view.itertuples():
        reg = (region.chrom, region.start, region.end)
        lo, hi = region.start // BIN, -(-region.end // BIN)
        n = hi - lo
        px = CisPixels(clr, region.chrom, 'weight')
        i, j, v, good = px.region(lo, hi)
        e = expected_curve(exp, region.name, n)
        later = view[(view.chrom == region.chrom) & (view.index > region.Index)]
        own = np.ones(n, bool)
        for other in later.itertuples():                               # a bin shared with a later region is its
            own[max(other.start // BIN - lo, 0):] = False
        mine = diagonal_expected(i, j, v, good, ig, own)
        assert np.array_equal(np.isnan(mine), np.isnan(e)), (ig, region.name, 'NaN diagonals')
        assert np.allclose(mine[np.isfinite(e)], e[np.isfinite(e)], rtol=1e-12, atol=0), (ig, region.name)
        expected += 1
        e[n - 3:] = np.nan                                             # far diagonals with no expected
        spans = [bin_span(s, t, BIN, lo) for s, t in
                 [(region.start, region.start + 7_500), (region.start + 7_000, region.start + 30_000),
                  (region.start + 10_000, region.start + 20_000),       # nested in the one before
                  (region.start + 30_000, region.start + 52_300), (region.start + 55_000, region.end)]]
        blocks = [(s, s) for s in spans] + [(a, b) for a, b in zip(spans, spans[1:]) if a[1] <= b[0]]
        for (got_sum, got_n), block in zip(block_oe(i, j, v, good, ig, e, blocks), blocks):
            ref_sum, ref_n = dense(clr, reg, 'weight', ig, e, block)
            assert got_n == ref_n, (ig, region.name, block, got_n, ref_n)
            assert np.isclose(got_sum, ref_sum, rtol=1e-12, atol=1e-12), (ig, region.name, block, got_sum, ref_sum)
            compared += 1

# the recipes end to end against the dense reading
bed = root / 'domains.bed'
pd.DataFrame({'chrom': ['chr1'] * 4 + ['chr2'] * 2, 'start': [0, 9_000, 40_000, 95_000, 3_000, 41_000],
              'end': [9_000, 40_000, 95_000, 150_000, 41_000, 88_000]}).to_csv(bed, sep='\t', header=False, index=False)
common = dict(resolution=BIN, chroms=['chr1', 'chr2'], view='chrom')
inputs = {'map': str(root / 'm.cool'), 'domains': str(bed)}
job(root / 'strength', 'domain_strength.py', inputs, parameters('domain_strength', **common))
job(root / 'adjacent', 'adjacent_domains.py', inputs, parameters('adjacent_domain_contacts', **common))
whole = pd.DataFrame({'chrom': list(sizes), 'start': 0, 'end': list(sizes.values()), 'name': list(sizes)})
exp = cooltools.expected_cis(clr, view_df=whole, ignore_diags=2, smooth=False, clr_weight_name='weight')
st = pd.read_csv(root / 'strength/out/domains.tsv', sep='\t')
for row in st.itertuples():
    e = expected_curve(exp, row.chrom, sizes[row.chrom] // BIN)
    s = bin_span(row.start, row.end, BIN)
    ref_sum, ref_n = dense(clr, (row.chrom, 0, sizes[row.chrom]), 'weight', 2, e, (s, s))
    assert row.n_valid == ref_n and np.isclose(row.intra_domain_oe, ref_sum / ref_n, rtol=1e-12), (row, ref_sum, ref_n)
adj = pd.read_csv(root / 'adjacent/out/pairs.tsv', sep='\t')
assert len(adj) == 4, adj
for row in adj.itertuples():
    e = expected_curve(exp, row.chrom, sizes[row.chrom] // BIN)
    block = (bin_span(row.start1, row.end1, BIN), bin_span(row.start2, row.end2, BIN))
    ref_sum, ref_n = dense(clr, (row.chrom, 0, sizes[row.chrom]), 'weight', 2, e, block)
    assert row.n_valid == ref_n and np.isclose(row.adjacent_domain_oe, ref_sum / ref_n, rtol=1e-12), (row, ref_sum, ref_n)
# ---- domain_strength's beside readings
toy(root / 'beside.cool', chroms=('chr1', 'chr2'))
bed = root / 'beside.bed'
pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr1', 'chr2', 'chr2'], 'start': [0, 6000, 15000, 2000, 9000],
              'end': [6000, 15000, 24000, 9000, 20000]}).to_csv(bed, sep='\t', header=False, index=False)
common = dict(resolution=1000, chroms=['chr1', 'chr2'], view='chrom')
inputs = {'map': str(root / 'beside.cool'), 'domains': str(bed)}
job(root / 'beside-strength', 'domain_strength.py', inputs, parameters('domain_strength', **common))
job(root / 'beside-score', 'domain_score.py', inputs, parameters('domain_score', **common))
st = pd.read_csv(root / 'beside-strength/out/domains.tsv', sep='\t')
sc = pd.read_csv(root / 'beside-score/out/domains.tsv', sep='\t')
key = ['chrom', 'start', 'end']
m = st.merge(sc[key + ['domain_score']], on=key, suffixes=('', '_measure'))
assert len(m) == len(st) == len(sc) == 5, (len(st), len(sc))
assert np.allclose(m.domain_score, m.domain_score_measure, rtol=1e-12, atol=0), m
s1 = pd.read_csv(root / 'beside-strength/out/summary.tsv', sep='\t').iloc[0]
s2 = pd.read_csv(root / 'beside-score/out/summary.tsv', sep='\t').iloc[0]
assert np.isclose(s1.domain_score, s2.domain_score, rtol=1e-12), (s1.domain_score, s2.domain_score)
pooled = (st.intra_domain_oe * st.n_valid).sum() / st.n_valid.sum()
assert np.isclose(s1.pooled_intra_domain_oe, pooled, rtol=1e-12), (s1.pooled_intra_domain_oe, pooled)
assert np.isclose(s1.intra_domain_oe, st.intra_domain_oe.mean(), rtol=1e-12)
assert not np.isclose(s1.pooled_intra_domain_oe, s1.intra_domain_oe), 'domains of unequal size should weigh apart'
print(f'PASS the expected from the pixels equals cooltools expected_cis in {expected} region x ignore_diags cases; '
      f'block_oe equals the dense O/E block in {compared} region x block x ignore_diags cases; the recipes equal the dense '
      'reading; the beside readings equal domain_score and the pixel-weighted mean')

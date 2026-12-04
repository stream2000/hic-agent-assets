"""domain_strength's one read of each chromosome's pixels (_domains.chrom_blocks): the cis expected from those pixels
(diagonal_expected) equals cooltools expected_cis (balanced.avg, smooth off) per view region, and the O/E blocks summed
from them (block_oe) equal the dense region matrix over cooltools' expected: on synthetic maps with bad bins (no
weight), empty stretches (zeros counted), diagonals with no expected, nested and edge domains, domains that touch and
domains with a gap, ignore_diags 0 to 3, two view regions on one chromosome, one of them starting inside a bin. Per
block the finite pixel count is equal and the sum agrees to 1e-12; the recipe's domains.tsv equals the dense
computation. On a real 10 kb map: the same values; domain_strength 150 s to 46 s.

Inside against between at matched distance, by hand on the dense O/E matrix (numpy, every pixel pair of good bins):
per distance the mean O/E inside a domain and between a domain and the next, weighted by the smaller pair count, per
band of distance and over all (summary and by_distance.tsv): at 1 kb bins (every distance in the first band; the other
bands empty with their reason) and at 50 kb bins over every band, with domains that leave a gap (distances shorter
than the gap have pixels inside and none between: they weigh nothing) and a masked stretch. Nested domains leave the
ratio and the bands empty with the reason, and domain_score and the per-domain values stay. domain_score per domain
is the share of a domain's balanced cis contacts inside it (scipy-free dense sums). The selection columns: domains
carrying selected_on count against the map read (selected on it, not on it), a table without the column counts every
domain unknown and puts a Choices line; boundaries carry the maps of both ends to the domain between them.
object_change(tables=domain_strength's per-domain tables, value=domain_score) reads the same per-domain values."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd

import json
import runpy
from unittest.mock import patch

from _fixture import RECIPES, job, parameters, toy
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

# ---- the recipe end to end against the dense reading
NESTED = 'the domains overlap or nest'
BANDS = [('0-200kb', 0, 2e5), ('200-500kb', 2e5, 5e5), ('500kb-1Mb', 5e5, 1e6), ('1-2Mb', 1e6, 2e6),
         ('over 2Mb', 2e6, np.inf), ('all', 0, np.inf)]


def labelled(root, recipe, inputs, params, label):
    """job() with the job's label in job.json, as the runtime gives a per-sample job."""
    root = Path(root)
    (root / 'tmp').mkdir(parents=True, exist_ok=True)
    payload = {'inputs': inputs, 'params': params, 'references': {}, 'tmp': str(root / 'tmp'), 'label': label,
               'out_dir': str(root / 'out'), 'result': str(root / 'result.json'), 'nproc': 1}
    (root / 'job.json').write_text(json.dumps(payload))
    with patch.object(sys, 'argv', [str(RECIPES / recipe), str(root / 'job.json')]):
        runpy.run_path(str(RECIPES / recipe), run_name='__main__')
    return json.loads((root / 'result.json').read_text())


def dense_oe(clr, chrom, n, ig):
    """The chromosome's dense O/E (cooltools expected_cis, whole chromosome) and its good bins."""
    whole = pd.DataFrame({'chrom': [chrom], 'start': [0], 'end': [clr.chromsizes[chrom]], 'name': [chrom]})
    exp = cooltools.expected_cis(clr, view_df=whole, ignore_diags=ig, smooth=False, clr_weight_name='weight')
    e = expected_curve(exp, chrom, n)
    M = clr.matrix(balance='weight').fetch(chrom)
    good = np.isfinite(clr.bins().fetch(chrom)['weight'].to_numpy())
    return M, e, good


def hand_matched(clr, domains, ig, size):
    """{band: (ratio, inside, between, pairs inside, pairs between)} by hand: every pixel pair of good bins (i, j),
    j - i = d >= ig with a finite non-zero expected, inside one domain or between a domain and the next in start order."""
    W, B = {}, {}
    for chrom, g in domains.groupby('chrom', sort=False):
        n = clr.chromsizes[chrom] // size + (clr.chromsizes[chrom] % size > 0)
        M, e, good = dense_oe(clr, chrom, n, ig)
        spans = sorted((s // size, -(-t // size)) for s, t in zip(g.start, g.end))
        for k, (a, b) in enumerate(spans):
            nxt = spans[k + 1] if k + 1 < len(spans) else None
            for i in range(a, b):
                for j in range(i, (nxt[1] if nxt else b)):
                    d = j - i
                    if d < ig or not (good[i] and good[j]) or not np.isfinite(e[d]) or e[d] == 0:
                        continue
                    x = M[i, j] / e[d] if np.isfinite(M[i, j]) else 0.0
                    into = W if j < b else (B if nxt and j >= nxt[0] else None)
                    if into is None:
                        continue
                    into.setdefault(d, []).append(x)
    out = {}
    for band, lo, hi in BANDS:
        ds = [d for d in set(W) | set(B) if lo <= d * size < hi]
        w = {d: min(len(W.get(d, [])), len(B.get(d, []))) for d in ds}
        nin, nbe = sum(len(W.get(d, [])) for d in ds), sum(len(B.get(d, [])) for d in ds)
        if not sum(w.values()):
            out[band] = (np.nan, np.nan, np.nan, nin, nbe)
            continue
        inside = sum(w[d] * np.mean(W[d]) for d in ds if w[d]) / sum(w.values())
        between = sum(w[d] * np.mean(B[d]) for d in ds if w[d]) / sum(w.values())
        out[band] = (inside / between, inside, between, nin, nbe)
    return out


def check_bands(path, hand, why_other=False):
    got = pd.read_csv(path, sep='\t').set_index('band')
    assert list(got.index) == [b for b, *_ in BANDS], got.index
    for band, (ratio, inside, between, nin, nbe) in hand.items():
        row = got.loc[band]
        assert row.n_pairs_inside == nin and row.n_pairs_between == nbe, (band, row, nin, nbe)
        if np.isnan(ratio):
            assert np.isnan(row.inside_over_between) and 'no distance in the band' in row.why_empty, (band, row)
            continue
        assert np.isclose(row.inside_over_between, ratio, rtol=1e-10), (band, row.inside_over_between, ratio)
        if band == 'all':
            assert np.isnan(row.inside_oe) and 'per band' in row.halves_why_empty, row
        else:
            assert np.isclose(row.inside_oe, inside, rtol=1e-10) and np.isclose(row.between_oe, between, rtol=1e-10), (band, row)
    return got


bed = root / 'domains.bed'
pd.DataFrame({'chrom': ['chr1'] * 4 + ['chr2'] * 2, 'start': [0, 9_000, 40_000, 95_000, 3_000, 41_000],
              'end': [9_000, 40_000, 95_000, 150_000, 41_000, 88_000]}).to_csv(bed, sep='\t', header=False, index=False)
common = dict(resolution=BIN, chroms=['chr1', 'chr2'], view='chrom')
inputs = {'map': str(root / 'm.cool'), 'domains': str(bed)}
r = job(root / 'strength', 'domain_strength.py', inputs, parameters('domain_strength', **common))
whole = pd.DataFrame({'chrom': list(sizes), 'start': 0, 'end': list(sizes.values()), 'name': list(sizes)})
exp = cooltools.expected_cis(clr, view_df=whole, ignore_diags=2, smooth=False, clr_weight_name='weight')
st = pd.read_csv(root / 'strength/out/domains.tsv', sep='\t')
for row in st.itertuples():
    e = expected_curve(exp, row.chrom, sizes[row.chrom] // BIN)
    s = bin_span(row.start, row.end, BIN)
    ref_sum, ref_n = dense(clr, (row.chrom, 0, sizes[row.chrom]), 'weight', 2, e, (s, s))
    assert row.n_valid == ref_n and np.isclose(row.intra_domain_oe, ref_sum / ref_n, rtol=1e-12), (row, ref_sum, ref_n)
    # domain score by hand: balanced upper-triangle pixels of the chromosome with j - i >= 2, inside over touching
    M = clr.matrix(balance='weight').fetch(row.chrom)
    U = np.triu(np.where(np.isfinite(M), M, 0), 2)
    a, b = s
    inside, touching = U[a:b, a:b].sum(), U[a:b, :].sum() + U[:, a:b].sum() - U[a:b, a:b].sum()
    assert np.isclose(row.domain_score, inside / touching, rtol=1e-10), (row, inside / touching)
    assert row.selected_on == 'unknown', row
hand = hand_matched(clr, pd.read_csv(bed, sep='\t', header=None, names=['chrom', 'start', 'end']), 2, BIN)
check_bands(root / 'strength/out/by_distance.tsv', hand)
summ = pd.read_csv(root / 'strength/out/summary.tsv', sep='\t').iloc[0]
assert np.isclose(summ.inside_over_between, hand['all'][0], rtol=1e-10) and summ.n_selected_unknown == 6, summ
assert np.isclose(summ.domain_score, st.domain_score.mean(), rtol=1e-12), summ
assert r['facts']['choices']['selected_on']['chosen'] == {'unknown': 6}, r['facts']

# ---- 50 kb bins: every band; domains with a gap, a masked stretch; selected_on from the table against the map read
BIG = 50_000
nb = 160                                                     # 8 Mb
bins = cooler.binnify(pd.Series({'chr1': nb * BIG}), BIG)
wb = rng.uniform(0.6, 1.6, nb)
wb[70:73] = np.nan
bins['weight'] = wb
px = [(i, j, int(rng.poisson(400 / (1 + j - i) ** 0.9 * (1.6 if (i // 30) == (j // 30) else 1.0))))
      for i in range(nb) for j in range(i, nb)]
px = pd.DataFrame([x for x in px if x[2] > 0], columns=['bin1_id', 'bin2_id', 'count'])
cooler.create_cooler(str(root / 'bands.cool'), bins, px)
big = cooler.Cooler(str(root / 'bands.cool'))
spans = [(0, 45), (45, 80), (84, 125), (125, 160)]                    # a gap of 4 bins between the 2nd and 3rd
doms = pd.DataFrame({'chrom': 'chr1', 'start': [a * BIG for a, _ in spans], 'end': [b * BIG for _, b in spans],
                     'selected_on': ['A1;A2', 'A1;A2', 'A1;A2:low', '']})
doms.to_csv(root / 'bands_domains.tsv', sep='\t', index=False)
params = parameters('domain_strength', resolution=BIG, chroms=['chr1'], view='chrom')
inputs = {'map': str(root / 'bands.cool'), 'domains': str(root / 'bands_domains.tsv')}
job(root / 'bands', 'domain_strength.py', inputs, params)
hand = hand_matched(big, doms, 2, BIG)
got = check_bands(root / 'bands/out/by_distance.tsv', hand)
assert got.inside_over_between.notna().sum() == 6, got                # every band holds both kinds
for label, want in (('A1', (3, 0, 3)), ('A2', (2, 1, 3)), ('B1', (0, 0, 0))):            # high, low, either way
    rl = labelled(root / f'bands-{label}', 'domain_strength.py', inputs, params, label)
    sm = pd.read_csv(rl['tables']['summary'], sep='\t').iloc[0]
    assert (sm.n_selected_high, sm.n_selected_low, sm.n_selected_on_read, sm.n_selected_unknown) == (*want, 0), (label, sm)
    assert 'choices' not in rl['facts'], rl['facts']
dt = pd.read_csv(root / 'bands/out/domains.tsv', sep='\t', keep_default_na=False)
assert list(dt.selected_on) == ['A1;A2', 'A1;A2', 'A1;A2:low', ''], dt

# ---- boundaries carry the maps of both ends to the domain between them
bnd = pd.DataFrame({'chrom': 'chr1', 'start': [0, 30 * BIG, 66 * BIG, 130 * BIG], 'end': [BIG, 31 * BIG, 67 * BIG, 131 * BIG],
                    'strength': 1.0, 'evaluable': True, 'selected_on': ['A1', 'A1;A2', 'B1', 'A1']})
bnd.to_csv(root / 'bands_boundaries.tsv', sep='\t', index=False)
job(root / 'from-boundaries', 'domain_strength.py', {'map': str(root / 'bands.cool'),
                                                      'domains': str(root / 'bands_boundaries.tsv')}, params)
fb = pd.read_csv(root / 'from-boundaries/out/domains.tsv', sep='\t')
assert list(fb.selected_on) == ['A1;A2', 'A1;A2;B1', 'B1;A1'], fb

# ---- nested domains: no next domain; the ratio and the bands empty with the reason, the rest read
nest = pd.DataFrame({'chrom': 'chr1', 'start': [0, 10 * BIG, 30 * BIG], 'end': [60 * BIG, 20 * BIG, 90 * BIG]})
nest.to_csv(root / 'bands_nested.tsv', sep='\t', index=False)
rn = job(root / 'nested', 'domain_strength.py', {'map': str(root / 'bands.cool'), 'domains': str(root / 'bands_nested.tsv')}, params)
sn = pd.read_csv(rn['tables']['summary'], sep='\t').iloc[0]
assert np.isnan(sn.inside_over_between) and NESTED in sn.inside_over_between_why_empty and np.isfinite(sn.domain_score), sn
bn = pd.read_csv(rn['tables']['by_distance'], sep='\t')
assert bn.inside_over_between.isna().all() and bn.why_empty.str.contains(NESTED).all(), bn
assert any(NESTED in x for x in rn['notes']), rn['notes']

# ---- object_change reads domain_score from domain_strength's per-domain tables
toy(root / 'beside.cool', chroms=('chr1', 'chr2'))
toy(root / 'beside2.cool', chroms=('chr1', 'chr2'), scale=3)
bed = root / 'beside.bed'
pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr1', 'chr2', 'chr2'], 'start': [0, 6000, 15000, 2000, 9000],
              'end': [6000, 15000, 24000, 9000, 20000]}).to_csv(bed, sep='\t', header=False, index=False)
common = dict(resolution=1000, chroms=['chr1', 'chr2'], view='chrom')
tables = []
for k, (name, cool, cond) in enumerate((('w1', 'beside.cool', 'WT'), ('k1', 'beside2.cool', 'KO'))):
    rk = job(root / f'beside-{name}', 'domain_strength.py', {'map': str(root / cool), 'domains': str(bed)},
             parameters('domain_strength', **common))
    tables.append({'label': name, 'path': rk['tables']['domains'], 'group': cond, 'unit': name, 'pair_with': '',
                   'stratum': ''})
oc = job(root / 'object-change', 'object_change.py', {'tables': tables},
         parameters('object_change', value='domain_score', reference_condition='WT'))
first = next(iter(oc['tables'].values()))
ch = pd.read_csv(first, sep='\t')
w = pd.read_csv(tables[0]['path'], sep='\t')
k = pd.read_csv(tables[1]['path'], sep='\t')
assert np.allclose(ch.reference_mean, w.domain_score) and np.allclose(ch.condition_mean, k.domain_score), ch
print('PASS the expected from the pixels equals cooltools expected_cis in '
      f'{expected} region x ignore_diags cases; block_oe equals the dense O/E block in {compared} cases; inside against '
      'between at matched distance equals the hand computation per band (1 kb and 50 kb bins, a gap, a masked '
      'stretch); nested domains leave it empty with the reason; the selection columns and selected_on of domains '
      'from boundaries; domain_score by hand; object_change reads domain_score from the per-domain tables')

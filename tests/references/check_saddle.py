"""compartment_strength (saddle.py):
- a zero A-B mean leaves that region's strength missing and keeps the other readings; a decade band with no pixel has no
  strength and its row says why (not_evaluable), so the band reading reads it as empty by definition;
- phased X copies selected beside the autosomes each get their own row (a copy with no track has no corner pixels and no
  strength), and the main saddle and its denominator stay on the autosomes;
- the one-read saddle equals cooltools 0.7.0 expected_cis + saddle per region (corners and sign classes, a distance
  band, a masked bin), and strength_by_distance equals cooltools saddle and saddle_strength in each decade band, on a
  map of 100 kb bins where every band holds pixels."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.saddle import digitize

from _fixture import BIN, N, job, parameters, poisson_map, result_table, toy

root = Path(sys.argv[1])

# ---- a zero A-B mean
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
bins['weight'] = 1.
pixels = []
for chrom in range(2):
    for i in range(N):
        for j in range(i, N):
            across = (i % 2) != (j % 2)
            value = 0 if chrom == 0 and across and j - i >= 3 else 10
            # Retain positive other-class pairs at the same odd diagonal for the expected.
            if chrom == 0 and across and j - i >= 3 and i % 4 == 0:
                value = 10
            pixels.append((chrom * N + i, chrom * N + j, value))
pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
map_path = root / 'zero_ab.cool'
cooler.create_cooler(str(map_path), bins, pixels)
track = root / 'zero_ab_track.tsv'
bins.assign(E1=np.where(bins.start // BIN % 4 == 0, np.nan, np.where(bins.start // BIN % 2, 1., -1.))).to_csv(
    track, sep='\t', index=False)
p = parameters('compartment_strength', classes='sign', chroms='all', view='chrom')
result = job(root / 'zero_ab', 'saddle.py', {'map': map_path, 'track': track}, p)
classes = result_table(result, 'classes').set_index('region')
assert classes.loc['chr1', 'AB_mean'] == 0
assert np.isnan(classes.loc['chr1', 'strength_product'])
assert np.isfinite(classes.loc['chr2', 'strength_product'])
assert np.isfinite(result_table(result, 'strength').iloc[0].strength)

# a decade band with no pixel (this 24 kb map has none beyond 1 Mb) has no strength, and its row says why
# (not_evaluable), so the across reading of the bands reads it as empty by definition, not as a value not found
bands = result_table(result, 'strength_by_distance').set_index('band')
for band in ('all', '0-1Mb'):
    assert np.isfinite(bands.loc[band, 'strength']) and not isinstance(bands.loc[band, 'not_evaluable'], str), bands
for band in ('1Mb-10Mb', '10Mb-'):
    assert np.isnan(bands.loc[band, 'strength']), bands
    assert isinstance(bands.loc[band, 'not_evaluable'], str) and bands.loc[band, 'not_evaluable'], bands

# ---- phased X copies
# Selecting phased X copies alongside autosomes leaves the main saddle and its denominator on the autosomes.
# Both copies get their own row and are still available for a query that asks for X.
mixed = toy(root / 'mixed.cool', ('chr1', 'chrXmat', 'chrXpat'))
classes = mixed.bins()[:][['chrom', 'start', 'end']]
classes['E1'] = (classes.start // BIN % 6) - 2.5
path = root / 'classes.tsv'
classes.loc[classes.chrom == 'chrXpat', 'E1'] = float('nan')
classes.to_csv(path, sep='\t', index=False)
inputs = {'map': mixed.uri, 'track': str(path)}
p = parameters('compartment_strength', classes='sign', chroms='all')
all_parts = job(root / 'mixed-saddle', 'saddle.py', inputs, p)
auto = job(root / 'auto-saddle', 'saddle.py', inputs, dict(p, chroms='autosomes'))
parts = result_table(all_parts, 'parts').set_index('part')
assert set(parts.index) == {'autosomes', 'chrXmat', 'chrXpat'}
assert (parts.loc[['autosomes', 'chrXmat'], 'corner_pixels'] > 0).all()
empty = parts.loc['chrXpat']
assert empty.corner_pixels == 0 and empty.regions_without_track == 'chrXpat'
assert np.isnan(empty.strength_product)
assert parts.loc['autosomes', 'strength_product'] == result_table(auto, 'strength').iloc[0].strength_product

# ---- against cooltools
rng = np.random.default_rng(3)
weight = rng.uniform(0.5, 1.5, 2 * N)
weight[5] = np.nan
path = root / 'cooltools.cool'
clr = poisson_map(path, {'chr1': N * BIN, 'chr2': N * BIN}, lambda i, j, same: 40 / (1 + j - i), rng, weight=weight,
                  cis_only=True, add=1)
bins = clr.bins()[:]
track = bins[['chrom', 'start', 'end']].assign(E1=np.sin(np.arange(len(bins)) / 2.0))
track_path = root / 'cooltools_track.tsv'
track.to_csv(track_path, sep='\t', index=False)
view = pd.DataFrame({'chrom': ['chr1', 'chr2'], 'start': [0, 0], 'end': [N * BIN] * 2, 'name': ['chr1', 'chr2']})

for classes, bands in (('corners', []), ('sign', [[0, 5 * BIN]])):
    p = parameters('compartment_strength', classes=classes, chroms='all', view='chrom', n_groups=6,
                   corner_fraction=0.34, distance_bands=bands)
    result = job(root / f'job-{classes}', 'saddle.py', {'map': path, 'track': track_path}, p)
    got = result_table(result, 'classes')
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name='weight', ignore_diags=2, smooth=False)
    from cooltools.lib.common import align_track_with_cooler
    aligned = align_track_with_cooler(track, clr, view_df=view, clr_weight_name='weight', mask_clr_bad_bins=True)
    if classes == 'corners':
        n, k = 6, 2
        dig = digitize(aligned.iloc[:, :4], n, qrange=(0, 1), digitized_suffix='.d')[0]
    else:
        n, k = 2, 1
        v = aligned.iloc[:, 3].to_numpy(float)
        dig = aligned.iloc[:, :3].copy()
        dig['E1.d'] = pd.Categorical(np.where(v > 0, 2, np.where(v < 0, 1, -1)), categories=np.arange(-1, n + 2),
                                     ordered=True)
    for lo, hi in [[0, -1]] + bands:
        lo_d = max(2, -(-lo // BIN))
        hi_d = -1 if hi < 0 else -(-hi // BIN) - 1
        for name in ('chr1', 'chr2'):
            v1 = view[view.name == name].reset_index(drop=True)
            if classes == 'corners':
                one = aligned.iloc[:, :4].copy()
                value = one.columns[3]
                one[value] = one[value].where(one.chrom == name)
                groups = digitize(one, n, qrange=(0, 1), digitized_suffix='.d')[0]
            else:
                groups = dig
            S, C = cooltools.saddle(clr, expected[expected.region1 == name].reset_index(drop=True), groups, 'cis', None,
                                    view_df=v1, min_diag=lo_d, max_diag=hi_d, clr_weight_name='weight')
            S, C = S[1:-1, 1:-1], C[1:-1, 1:-1]
            row = got[(got.region == name) & (got.low_bp == lo) & (got.high_bp == hi)].iloc[0]
            for block, (a, b) in {'AA': (slice(n - k, n),) * 2, 'BB': (slice(0, k),) * 2,
                                  'AB': (slice(n - k, n), slice(0, k))}.items():
                assert row[f'{block}_count'] == C[a, b].sum(), (classes, name, block)
                assert np.isclose(row[f'{block}_sum'], S[a, b].sum(), rtol=1e-9, atol=0), (classes, name, block)
print('saddle sums and counts equal cooltools per region')

# strength_by_distance: the genome saddle at each decade band's diagonals (below 1 Mb, 1-10 Mb, 10 Mb and more), against
# cooltools saddle (min_diag, max_diag) and saddle_strength directly, on a map whose bins are large enough that every
# band holds pixels: 100 kb bins, two chromosomes of 12 Mb (diagonals 2-9, 10-99 and 100-119)
from cooltools.api.saddle import saddle_strength
import _saddle

BIG, M = 100_000, 120
rng = np.random.default_rng(5)
weight = rng.uniform(0.5, 1.5, 2 * M)
weight[7] = np.nan
path = root / 'decades.cool'
clr = poisson_map(path, {'chr1': M * BIG, 'chr2': M * BIG}, lambda i, j, same: 40 / (1 + j - i), rng, weight=weight,
                  cis_only=True, add=1, binsize=BIG)
bins = clr.bins()[:]
track = bins[['chrom', 'start', 'end']].assign(E1=np.sin(np.arange(len(bins)) / 3.0))
track_path = root / 'decades_track.tsv'
track.to_csv(track_path, sep='\t', index=False)
view = pd.DataFrame({'chrom': ['chr1', 'chr2'], 'start': [0, 0], 'end': [M * BIG] * 2, 'name': ['chr1', 'chr2']})
p = parameters('compartment_strength', chroms='all', view='chrom', n_groups=6, corner_fraction=0.34)
result = job(root / 'job-decades', 'saddle.py', {'map': path, 'track': track_path}, p)
by_distance = result_table(result, 'strength_by_distance')
classes = result_table(result, 'classes')
assert sorted(map(tuple, classes[['low_bp', 'high_bp']].drop_duplicates().to_numpy().tolist())) == [(0, -1)], \
    'a decade band nobody asked for stays out of classes.tsv'
assert [list(r) for r in by_distance[['low_bp', 'high_bp']].to_numpy()] == [[0, -1]] + _saddle.DECADE_BANDS
expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name='weight', ignore_diags=2, smooth=False)
aligned = align_track_with_cooler(track, clr, view_df=view, clr_weight_name='weight', mask_clr_bad_bins=True)
n, k = 6, 2
dig = digitize(aligned.iloc[:, :4], n, qrange=(0, 1), digitized_suffix='.d')[0]
for lo, hi in [[0, -1]] + _saddle.DECADE_BANDS:
    lo_d = max(2, -(-lo // BIG))
    hi_d = -1 if hi < 0 else -(-hi // BIG) - 1
    S = C = 0
    for name in ('chr1', 'chr2'):
        v1 = view[view.name == name].reset_index(drop=True)
        s, c = cooltools.saddle(clr, expected[expected.region1 == name].reset_index(drop=True), dig, 'cis', None,
                                view_df=v1, min_diag=lo_d, max_diag=hi_d, clr_weight_name='weight')
        S, C = S + s[1:-1, 1:-1], C + c[1:-1, 1:-1]
    assert C.sum() > 0, (lo, hi, 'every decade band holds pixels on this map')
    with np.errstate(invalid='ignore', divide='ignore'):
        ratios = saddle_strength(S, C)
    row = by_distance[(by_distance.low_bp == lo) & (by_distance.high_bp == hi)].iloc[0]
    assert row['band'] == ('all' if [lo, hi] == [0, -1] else _saddle.band_label(lo, hi)), row
    assert np.isfinite(row['strength']) and np.isclose(row['strength'], ratios[k], rtol=1e-9), (lo, hi, row['strength'], ratios[k])
    if [lo, hi] == [0, -1]:
        main = result_table(result, 'strength')['strength'].iloc[0]
        assert np.isclose(row['strength'], main, rtol=1e-9), 'the all-distance row is the main reading'
print('strength_by_distance equals cooltools saddle and saddle_strength in every decade band')

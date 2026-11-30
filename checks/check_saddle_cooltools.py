"""compartment_strength's one-read saddle equals cooltools 0.7.0 expected_cis + saddle per region (corners and sign
classes, a distance band, a masked bin), as the recipe did before it read each region once."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.saddle import digitize

from _fixture import BIN, N, job, parameters, result_table

root = Path(sys.argv[1])
rng = np.random.default_rng(3)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
weight = rng.uniform(0.5, 1.5, len(bins))
weight[5] = np.nan
bins['weight'] = weight
pixels = [(i, j, int(rng.poisson(40 / (1 + j - i)) + 1)) for c in range(2) for i in range(c * N, (c + 1) * N)
          for j in range(i, (c + 1) * N)]
pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
path = root / 'map.cool'
cooler.create_cooler(str(path), bins, pixels)
clr = cooler.Cooler(str(path))
track = bins[['chrom', 'start', 'end']].assign(E1=np.sin(np.arange(len(bins)) / 2.0))
track_path = root / 'track.tsv'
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

# strength_by_distance and strength_by_extent: the genome saddle at each band's diagonals and every corner extent,
# against cooltools saddle (min_diag, max_diag) and saddle_strength directly. The toy map is 24 kb long, so the decade
# bands are scaled down to its size (the recipe reads _saddle.DECADE_BANDS at call time).
import _saddle
from cooltools.api.saddle import saddle_strength

small = [[0, 5 * BIN], [5 * BIN, 12 * BIN], [12 * BIN, -1]]
_saddle.DECADE_BANDS[:] = small
p = parameters('compartment_strength', chroms='all', view='chrom', n_groups=6, corner_fraction=0.34)
result = job(root / 'job-bands', 'saddle.py', {'map': path, 'track': track_path}, p)
by_distance, by_extent = result_table(result, 'strength_by_distance'), result_table(result, 'strength_by_extent')
classes = result_table(result, 'classes')
assert sorted(map(tuple, classes[['low_bp', 'high_bp']].drop_duplicates().to_numpy().tolist())) == [(0, -1)], \
    'a decade band nobody asked for stays out of classes.tsv'
assert [list(r) for r in by_distance[['low_bp', 'high_bp']].to_numpy()] == [[0, -1]] + small
n, k = 6, 2
dig = digitize(aligned.iloc[:, :4], n, qrange=(0, 1), digitized_suffix='.d')[0]
for lo, hi in [[0, -1]] + small:
    lo_d = max(2, -(-lo // BIN))
    hi_d = -1 if hi < 0 else -(-hi // BIN) - 1
    S = C = 0
    for name in ('chr1', 'chr2'):
        v1 = view[view.name == name].reset_index(drop=True)
        s, c = cooltools.saddle(clr, expected[expected.region1 == name].reset_index(drop=True), dig, 'cis', None,
                                view_df=v1, min_diag=lo_d, max_diag=hi_d, clr_weight_name='weight')
        S, C = S + s[1:-1, 1:-1], C + c[1:-1, 1:-1]
    with np.errstate(invalid='ignore', divide='ignore'):
        ratios = saddle_strength(S, C)
    row = by_distance[(by_distance.low_bp == lo) & (by_distance.high_bp == hi)].iloc[0]
    assert row['band'] == ('all' if [lo, hi] == [0, -1] else _saddle.band_label(lo, hi)), row
    assert np.isclose(row['strength'], ratios[k], rtol=1e-9), (lo, hi, row['strength'], ratios[k])
    if [lo, hi] == [0, -1]:
        # n 6: 0.1 and 0.2 give 1 group, 0.34 (the call's), 0.3 and 0.4 give 2, 0.5 gives 3; the call's value names its k
        assert list(by_extent.corner_bins) == [1, 2, 3], by_extent
        assert list(by_extent.corner_fraction) == [0.1, 0.34, 0.5], by_extent
        assert np.allclose(by_extent.strength, ratios[[1, 2, 3]], rtol=1e-9)
        main = result_table(result, 'strength')['strength'].iloc[0]
        assert np.isclose(by_extent.loc[by_extent.corner_fraction == 0.34, 'strength'].iloc[0], main, rtol=1e-12), \
            'the extent of corner_fraction is the main reading'
        assert np.isclose(row['strength'], main, rtol=1e-9), 'the all-distance row is the main reading'
print('strength_by_distance and strength_by_extent equal cooltools saddle and saddle_strength')

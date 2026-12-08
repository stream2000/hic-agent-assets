"""insulation_track's diamond sums (_boundary.range_sum_diamond, one pass over the pixels) equal cooltools 0.7.0's
insul_diamond (window^2 passes) on synthetic maps: several chromosomes, bad bins (no weight), an empty stretch no pixel
reaches, windows of 1 to 9 bins, ignore_diags 0 to 3, balanced and stored values. The score, valid pixels and both sums
agree to 1e-9 (relative), NaN where cooltools gives NaN; insulation_frame (which reads the sums from the range-sum
kernel) gives the same track, strengths and calls as cooltools.insulation run unpatched. A window of 3.5 bins is read
on the bin grid as 4 (half a bin rounded up), as the boundary comparisons read it.
On real maps (Q24, 10 kb, 500 kb square; iteration 4 replay of the type): score within 4e-11, identical calls, about
8 s per map against minutes."""
import sys
from pathlib import Path

import cooler
import cooltools
import cooltools.api.insulation as ci
import numpy as np
import pandas as pd

from _fixture import RECIPES, job, parameters  # noqa: F401  (puts the recipes on the path)
from _boundary import insulation_frame, range_sum_diamond

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
BIN = 1000
rng = np.random.default_rng(3)


def toy(path, sizes):
    bins = cooler.binnify(pd.Series(sizes), BIN)
    weight = rng.uniform(0.5, 2.0, len(bins))
    weight[rng.random(len(bins)) < 0.08] = np.nan                 # bad bins
    bins['weight'] = weight
    pixels, offset = [], 0
    for c, size in sizes.items():
        n = size // BIN
        for i in range(n):
            if c == 'chr2' and 30 <= i < 45:                       # an empty stretch: no pixel reaches its centres
                continue
            for j in range(i, min(n, i + 25)):
                if (c == 'chr2' and 30 <= j < 45) or rng.random() < 0.25:
                    continue
                pixels.append((offset + i, offset + j, int(rng.integers(1, 50)) + 80 // (1 + j - i)))
        offset += n
    pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(path), bins, pixels)
    return cooler.Cooler(str(path))


clr = toy(root / 'toy.cool', {'chr1': 90 * BIN, 'chr2': 120 * BIN, 'chr3': 40 * BIN})
nbins = len(clr.bins())
selector = ci.CSRSelector(clr.open('r'), shape=(nbins, nbins), field='count', chunksize=500)   # several chunks
compared = 0
for chrom in clr.chromnames:
    region = (chrom, 0, int(clr.chromsizes[chrom]))
    bins = clr.bins().fetch(region)
    c0, c1 = clr.extent(region)
    for weight in ('weight', None):
        for window in (1, 2, 3, 5, 9):
            for ignore in (0, 1, 2, 3):
                query = selector[c0:c1, c0:c1]
                stock = ci.insul_diamond(query, bins, window=window, ignore_diags=ignore, clr_weight_name=weight)
                fast = range_sum_diamond(query, bins, window=window, ignore_diags=ignore, clr_weight_name=weight)
                for name, a, b in zip(('score', 'n_pixels', 'sum_balanced', 'sum_counts'), stock, fast):
                    a, b = np.asarray(a, float), np.asarray(b, float)
                    assert np.array_equal(np.isnan(a), np.isnan(b)), (chrom, weight, window, ignore, name, 'NaN')
                    assert np.array_equal(np.isinf(a), np.isinf(b)), (chrom, weight, window, ignore, name, 'inf')
                    ok = np.isfinite(a)
                    assert np.allclose(a[ok], b[ok], rtol=1e-9, atol=1e-12), (chrom, weight, window, ignore, name)
                compared += 1

chroms = list(clr.chromnames)
view = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms], 'name': chroms})
for window in (3, 5):
    stock = cooltools.insulation(clr, [window * BIN], view_df=view, ignore_diags=2, clr_weight_name='weight',
                                 min_frac_valid_pixels=0.66, threshold='Li')
    track, _ = insulation_frame(clr, window * BIN, chroms, 'weight', 2, 0.66, 'Li')
    w = window * BIN
    for ours, theirs in (('log2_insulation_score', f'log2_insulation_score_{w}'),
                         ('boundary_strength', f'boundary_strength_{w}'), ('n_valid_pixels', f'n_valid_pixels_{w}')):
        a, b = stock[theirs].to_numpy(float), track[ours].to_numpy(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), (window, ours)
        ok = np.isfinite(a)
        assert np.allclose(a[ok], b[ok], rtol=1e-9, atol=1e-12), (window, ours)
    assert (stock[f'is_boundary_{w}'].fillna(False).astype(bool).to_numpy() == track.is_boundary.to_numpy()).all(), window
    assert ci.insul_diamond is not range_sum_diamond                # the patch is undone after the call
    # the measure itself (recipes/insulation.py) on the same map gives cooltools' track: archived as a test row
    result = job(root / f'track-{window}', 'insulation.py', {'map': clr.uri},
                 parameters('insulation_track', resolution=BIN, window=w, chroms='all', crane_flank_bp=10 * BIN))
    measured = pd.read_csv(result['tables']['track'], sep='\t')
    a, b = stock[f'log2_insulation_score_{w}'].to_numpy(float), measured.log2_insulation_score.to_numpy(float)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(a)], rtol=1e-9), window
# a window off the bin grid: 3.5 bins is read as 4 (half a bin rounded up), the window the boundary comparisons read the
# same track at (check_window takes it), and the track equals the one made at 4000 bp
from _boundary_calls import check_window, window_on_grid
result = job(root / 'track-off-grid', 'insulation.py', {'map': clr.uri},
             parameters('insulation_track', resolution=BIN, window=3500, chroms='all', crane_flank_bp=10 * BIN))
summary = pd.read_csv(result['tables']['summary'], sep='\t').iloc[0]
assert summary.window_bp == 4000 == window_on_grid(3500, BIN) and summary.window_bins == 4, summary
check_window({'window': 3500}, int(summary.window_bp), BIN, 'boundary_count_change')
stock = cooltools.insulation(clr, [4000], view_df=view, ignore_diags=2, clr_weight_name='weight',
                             min_frac_valid_pixels=0.66, threshold='Li')
measured = pd.read_csv(result['tables']['track'], sep='\t')
a, b = stock['log2_insulation_score_4000'].to_numpy(float), measured.log2_insulation_score.to_numpy(float)
assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(a)], rtol=1e-9)
assert (stock['is_boundary_4000'].fillna(False).astype(bool).to_numpy() == measured.is_boundary.to_numpy()).all()
assert any('is read as 4000 bp' in n for n in result['notes']), result['notes']
print(f'PASS range-sum diamond equals cooltools insul_diamond in {compared} chromosome x weight x window x ignore_diags '
      'cases; insulation_frame equals cooltools.insulation at two windows; a 3.5-bin window is read as 4 bins')

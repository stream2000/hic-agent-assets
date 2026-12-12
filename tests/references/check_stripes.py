"""site_stripe_profile in two windows, on a 10 kb map with a long chromosome (3 Mb: its anchors hold the +-1 Mb long
window) and a short one (1.5 Mb: its anchors hold only the +-100 kb near window), stripes planted on the 3prime side
of every anchor. The near window against coolpup.py 1.1.0 run here (coolpuppy.pileup local, the expected given:
cooltools expected_cis per chromosome, the weight's ignore_diags masked): mean_oe_3prime and mean_oe_5prime are the
mean of the pileup's centre column below and row left of the centre over one bin to 100 kb, insulation_strength
coolpuppy's get_insulation_strength of that aggregate, over all five anchors. The reach over the three anchors of the
long chromosome: coolpup.py's pileup at +-1 Mb, its 3prime profile's centred 5-bin running mean, the first distance
past its peak at or below O/E 1, computed here. A call on the short chromosome alone: the amplitude as before on its
anchors, the reach empty with its reason, no anchor for it."""
import sys
from pathlib import Path

import cooltools
import numpy as np
import pandas as pd
from _fixture import job, parameters, poisson_map

root = Path(sys.argv[1])
BIN = 10_000
SIZES = {'chr1': 3_000_000, 'chr2': 1_500_000}
NEAR, FAR = 100_000, 1_000_000
ANCHORS = {'chr1': [1_200_000, 1_500_000, 1_800_000], 'chr2': [500_000, 800_000]}
off = {'chr1': 0, 'chr2': SIZES['chr1'] // BIN}
at = np.array([off[c] + p // BIN for c, ps in ANCHORS.items() for p in ps])


def rate(i, j, same):
    base = np.where(same, 300.0 / (1 + np.abs(j - i)), 0.5)
    stripe = np.isin(i, at) & same & (j > i) & (j - i <= 40)       # the 3prime side, 400 kb, fading
    return base * np.where(stripe, 1 + 1.5 * np.exp(-(j - i) / 15), 1.0)


clr = poisson_map(root / 'map.cool', SIZES, rate, np.random.default_rng(5), weight=1.0, binsize=BIN)
pd.DataFrame([(c, p, p + 1) for c, ps in ANCHORS.items() for p in ps]).to_csv(root / 'anchors.bed', sep='\t',
                                                                             header=False, index=False)
p = parameters('site_stripe_profile', resolution=BIN, flank=FAR, near_flank=NEAR)
r = job(root / 'two-windows', 'stripes.py', {'map': clr.uri, 'sites': str(root / 'anchors.bed')}, p)
s = pd.read_csv(r['tables']['summary'], sep='\t').iloc[0]
assert (s.n_windows, s.n_anchors_reach, s.n_anchors_without_reach) == (5, 3, 2), s


def coolpup_matrix(anchors, flank):
    from coolpuppy import coolpup
    view = pd.DataFrame({'chrom': list(SIZES), 'start': 0, 'end': list(SIZES.values()), 'name': list(SIZES)})
    exp = cooltools.expected_cis(clr, view_df=view, ignore_diags=0, smooth=False, aggregate_smoothed=False)
    exp.loc[exp.dist < 2, ['balanced.sum', 'balanced.avg', 'count.sum', 'count.avg']] = np.nan
    exp['balanced.avg'] = exp['balanced.avg'].where(exp['balanced.avg'] > 0)
    row = coolpup.pileup(clr, anchors, features_format='bed', view_df=view, expected_df=exp, flank=flank, min_diag=2,
                         local=True, nproc=1).iloc[0]
    m = np.asarray(row['data'], dtype=np.float32).astype(float)
    n = np.asarray(row['num'], dtype=int)
    n = np.maximum(n, n.T)
    return np.where(n > 0, m, np.nan)


bed = pd.read_csv(root / 'anchors.bed', sep='\t', header=None, names=['chrom', 'start', 'end'])
near = coolpup_matrix(bed, NEAR)
k = NEAR // BIN
assert np.isclose(s.mean_oe_3prime, np.nanmean(near[k + 1:, k]), rtol=1e-6), (s.mean_oe_3prime, np.nanmean(near[k + 1:, k]))
assert np.isclose(s.mean_oe_5prime, np.nanmean(near[k, :k][::-1]), rtol=1e-6)
from coolpuppy.lib.numutils import get_insulation_strength          # noqa: E402
assert np.isclose(s.insulation_strength, get_insulation_strength(near.copy(), ignore_central=0, ignore_diags=2), rtol=1e-6)
assert s.mean_oe_3prime > s.mean_oe_5prime                          # the planted side
far = coolpup_matrix(bed[bed.chrom == 'chr1'], FAR)
K = FAR // BIN
prof = far[K + 1:, K]
smooth = pd.Series(prof).rolling(5, center=True, min_periods=5).mean().to_numpy()
ok = np.flatnonzero(np.isfinite(smooth))
peak = ok[np.argmax(smooth[ok])]
below = [x for x in ok if x > peak and smooth[x] <= 1]
assert below and np.isclose(s.reach_3prime_bp, (below[0] + 1) * BIN), (s.reach_3prime_bp, below[:3])
prof = pd.read_csv(r['tables']['profiles'], sep='\t')
assert set(prof.window_flank_bp) == {NEAR, FAR} and len(pd.read_csv(r['tables']['aggregate'], sep='\t')) == (2 * k + 1) ** 2
bands = pd.read_csv(r['tables']['bands'], sep='\t')
assert bands.window_flank_bp.iloc[0] == NEAR and set(bands.window_flank_bp.iloc[1:]) == {FAR}, bands
# A wider near window loses chr2. The default beside it still uses both chromosomes and the entire 100 kb.
wide = job(root / 'wide', 'stripes.py', {'map': clr.uri, 'sites': str(root / 'anchors.bed')},
           {**p, 'near_flank': FAR, 'band': [200_000, 400_000]})
widths = pd.read_csv(wide['tables']['bands'], sep='\t').set_index('band')
default = widths.loc['default_near_100kb']
assert widths.loc['summary', 'n_windows'] == 3 and default.n_windows == 5
assert (default.band_low_bp, default.band_high_bp) == (BIN, NEAR)
assert np.isclose(default.mean_oe_3prime, np.nanmean(near[k + 1:, k]), rtol=1e-6)
assert np.isclose(default.mean_oe_5prime, np.nanmean(near[k, :k]), rtol=1e-6)
# the short chromosome alone: no anchor holds the long window
q = job(root / 'short', 'stripes.py', {'map': clr.uri, 'sites': str(root / 'anchors.bed')},
        parameters('site_stripe_profile', resolution=BIN, flank=FAR, near_flank=NEAR, chroms=['chr2']))
t = pd.read_csv(q['tables']['summary'], sep='\t', keep_default_na=False).iloc[0]
assert t.reach_3prime_bp == '' and t.reach_3prime_why_empty.startswith('no anchor holds the +-1,000,000 bp window'), t
assert int(t.n_windows) == 2 and int(t.n_anchors_reach) == 0 and float(t.mean_oe_3prime) > 1, t
near2 = coolpup_matrix(bed[bed.chrom == 'chr2'], NEAR)
assert np.isclose(float(t.mean_oe_3prime), np.nanmean(near2[k + 1:, k]), rtol=1e-6)
print('site_stripe_profile two windows pass: near', round(s.mean_oe_3prime, 4), 'reach', s.reach_3prime_bp)

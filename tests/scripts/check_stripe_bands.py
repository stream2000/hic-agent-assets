"""site_stripe_profile bands: the long window cut at the powers of ten of distance (one bin to the flank), the summary
row equal to the band mean of the near window's profile, and far_near the farthest decade band over the nearest; a
profile that rises near the anchor and falls far from it gives opposite changes near and far that a band spanning both
averages out; with no long window the decade bands are the near window's."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixture  # noqa: E402,F401  (puts the recipes on the path)
from stripes import band_readouts, decade_bands  # noqa: E402

assert decade_bands(10_000, 3_000_000) == [(10_000, 100_000), (100_000, 1_000_000), (1_000_000, 3_000_000)]
assert decade_bands(5_000, 100_000) == [(5_000, 10_000), (10_000, 100_000)]
assert decade_bands(25_000, 100_000) == [(25_000, 100_000)]
size, flank = 10_000, 3_000_000
d = np.arange(1, flank // size + 1) * size


def profile(near, far):
    v = np.where(d < 100_000, 1.2 + near, np.where(d < 1_000_000, 1.1, 0.95 + far))
    return pd.DataFrame({'direction': np.repeat(['5prime', '3prime'], len(d)), 'distance_bp': np.tile(d, 2),
                         'value': np.tile(v, 2)})


ref, cond = profile(0, 0), profile(0.1, -0.02)
w = lambda prof, f: {'profiles': prof, 'flank': f}
bands_ref, ratio_ref = band_readouts(w(ref, flank), w(ref, flank), size, (size, flank))
bands, ratio = band_readouts(w(cond, flank), w(cond, flank), size, (size, flank))
assert list(bands.band) == ['summary', '10000-100000', '100000-1000000', '1000000-3000000'], list(bands.band)
assert np.isclose(bands.mean_oe_3prime.iloc[0], cond[cond.direction.eq('3prime')].value.mean())
delta = (bands.mean_oe_3prime - bands_ref.mean_oe_3prime).to_numpy()
assert delta[1] > 0 > delta[3] and np.isclose(delta[2], 0), delta
assert np.isclose(ratio['far_near_3prime'], 0.93 / 1.3) and ratio['far_near_3prime_bands'] == '1000000-3000000 over 10000-100000'
assert ratio['far_near_3prime'] < ratio_ref['far_near_3prime']
# a given band: the summary row reads it; one decade band with a value: no far_near
part, _ = band_readouts(w(cond, flank), w(cond, flank), size, (100_000, 990_000))
assert part.band_low_bp.iloc[0] == 100_000 and np.isclose(part.mean_oe_3prime.iloc[0], 1.1)
near = w(cond[cond.distance_bp < 100_000], 90_000)
_, one = band_readouts(near, None, size, (size, 90_000))
assert np.isnan(one['far_near_3prime']) and 'no far band' in one['far_near_3prime_bands']
# the summary row reads the near window, the decade bands the long one
mixed, _ = band_readouts(near, w(ref, flank), size, (size, 90_000))
assert np.isclose(mixed.mean_oe_3prime.iloc[0], 1.3) and list(mixed.window_flank_bp) == [90_000] + [flank] * 3
assert np.isclose(mixed.mean_oe_3prime.iloc[1], 1.2), mixed
print('ok: stripe decade bands')

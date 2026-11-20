"""Loop strength over a local background, the two readings the field reports beside a loop's own enrichment.

- donut (HiCCUPS, Rao 2014; cooltools 0.7.0 dotfinder): a loop pixel against the pixels around it. cooltools'
  locally adjusted expected is E_raw(c) * KO / KE, KO and KE the donut kernel's sums of balanced observed and
  balanced expected; observed / locally adjusted expected = (O/E at the centre) / (sum O / sum E over the donut).
  The kernel is cooltools' (get_kernel(w, p, "donut")) at the size cooltools recommends for the bin size
  (recommend_kernels: w, p = 3, 1 at 18-28 kb, 5, 2 at 8-18 kb, 7, 4 at 4-8 kb; none above 28 kb).
- APA P2LL (Juicer APA, Rao 2014; juicebox APARegionStatistics, APA defaults): the balanced observed matrices of
  every loop summed into one (2w+1)^2 matrix (w = 10 bins, NaN counted 0), the central pixel over the mean of the
  lower-left corner box (the last `corner` rows x the first `corner` columns: the pixels nearer the diagonal;
  corner 6 bins, 3 at 5 kb), loops at least 30 bins apart (Juicer -n 30).

Both are ratios to the loop's own surroundings, so they cancel a change of the contact level around the loop (a
change of P(s) or of the domain); the centre O/E (measure_loops' center_oe) divides by the genome-wide average at
the loop's distance instead."""
import numpy as np
import pandas as pd

# cooltools 0.7.0 api/dotfinder.py recommend_kernels: (largest bin size, w, p); above 28 kb no kernel
DONUT_SIZES = ((8000 - 1, 7, 4), (18000 - 1, 5, 2), (28000, 3, 1))
# Juicer APA (juicebox tools/clt/juicer/APA.java): window 10, minimum peak distance 30, corner 6 (3 at 5 kb)
APA_WINDOW, APA_MIN_DISTANCE, APA_CORNER = 10, 30, {5000: 3}


def donut_size(binsize):
    """(w, p) of the HiCCUPS donut cooltools recommends for this bin size, None above 28 kb or below 4 kb."""
    if binsize < 4000:
        return None
    for top, w, p in DONUT_SIZES:
        if binsize <= top:
            return w, p
    return None


def donut_mask(width, w, p):
    """cooltools.lib.numutils.get_kernel(w, p, 'donut') placed at the centre of a width x width window (bool)."""
    y, x = np.ogrid[-(width // 2):width // 2 + 1, -(width // 2):width // 2 + 1]
    inside = (np.abs(x) <= w) & (np.abs(y) <= w)
    inner = (np.abs(x) <= p) & (np.abs(y) <= p)
    return inside & ~inner & (x != 0) & (y != 0)


def regions_of(frame, view):
    """The view region holding each loop's first anchor midpoint (as cooltools assigns the view), by name."""
    mid = ((frame.start1 + frame.end1) // 2).to_numpy()
    names = np.full(len(frame), None, dtype=object)
    for r in view.itertuples(index=False):
        names[(frame.chrom1.to_numpy() == r.chrom) & (mid >= r.start) & (mid < r.end)] = r.name
    return names


def expected_stack(frame, table, view, binsize, width, column):
    """Balanced expected at every pixel of each loop's window (n, width, width): the window cooltools pileup cuts
    (expand_align_features: centre bin floor(midpoint / bin) +- flank bins), the expected of the loop's region at
    the pixel's diagonal |bin2 - bin1|. Pixels the observed/expected stack masks are masked by the caller."""
    half = width // 2
    c1 = np.floor((frame.start1 + frame.end1).to_numpy() / 2 / binsize).astype(int)
    c2 = np.floor((frame.start2 + frame.end2).to_numpy() / 2 / binsize).astype(int)
    offsets = np.arange(-half, half + 1)
    diag = np.abs((c2 - c1)[:, None, None] + offsets[None, None, :] - offsets[None, :, None])
    out = np.full((len(frame), width, width), np.nan)
    names = regions_of(frame, view)
    for name in pd.unique(names):
        if name is None:
            continue
        rows = table.loc[(table.region1.astype(str) == str(name)) & (table.region2.astype(str) == str(name))]
        curve = rows.set_index('dist')[column].reindex(np.arange(int(rows.dist.max()) + 1)).to_numpy(dtype=float)
        sel = names == name
        d = diag[sel]
        out[sel] = np.where(d < len(curve), curve[np.minimum(d, len(curve) - 1)], np.nan)
    return out


def donut_oe(stacks, expected, w, p):
    """Per loop and sample: sum O / sum E over the donut's finite pixels (O = O/E x E), NaN without one."""
    mask = donut_mask(stacks.shape[-1], w, p)
    finite = np.isfinite(stacks) & np.isfinite(expected) & mask
    observed = np.where(finite, stacks * expected, 0).sum(axis=(-2, -1))
    background = np.where(finite, expected, 0).sum(axis=(-2, -1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(background > 0, observed / background, np.nan)


def apa_corner(binsize):
    return APA_CORNER.get(binsize, 6)


def p2ll(summed, corner):
    """Juicer APARegionStatistics peak2LL of one summed APA matrix: central pixel / mean of the lower-left box."""
    n = summed.shape[0]
    low_left = summed[n - corner:, :corner]
    mean = low_left.mean()
    return float(summed[n // 2, n // 2] / mean) if mean > 0 else np.nan

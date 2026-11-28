"""CustardPy 3.6.1 (custardpy 0.9.2) computations, ported line for line from the package in the image so that a light
measure gives the numbers the lab's scripts give, from a cooler. Each function names the source it ports.

- `dense_rpm`: a chromosome's dense matrix scaled to 1e7 contacts (custardpy HiCmodule.JuicerMatrix("RPM", ...) and
  InsulationScore.py main: matrix * num4norm / nansum(matrix)).
- `calceach`, `multiscale`: custardpy InsulationScore.calceach and MultiInsulationScore.
- `boundary_runs`: getBoundaryfromInsulationScore (0 < score < thre, then bedtools merge -d 1).
- `complement`: bedtools complement -L (the TADs of makeInsulationScore.sh).
- `log_ratio_stack`, `drf_arrays`: custardpy DirectionalRelativeFreq.make3dmatrixRatio and getDirectionalRelativeFreq.
"""
import numpy as np
import pandas as pd

NUM4NORM = 10_000_000      # InsulationScore.py --num4norm default; JuicerMatrix("RPM") uses the same constant
MI_MAX = 1_000_000         # InsulationScore.py: MultiInsulationScore(matrix.values, 1000000, 100000, resolution)
MI_STEP = 100_000


def weight_arg(weight):
    """cooler balance argument for a light `weight` parameter: NONE = the stored values (cooler_dump.py --raw)."""
    return False if str(weight).upper() == 'NONE' else weight


def dense_rpm(clr, chrom, weight):
    """The chromosome's dense matrix (masked bins NaN when balanced) in contacts per 1e7 over the chromosome's own sum,
    as CustardPy reads a Matrix/ dump: cooler_dump.py writes clr.matrix(balance=...).fetch(chrom), and JuicerMatrix
    ("RPM") or InsulationScore.py scales it by 1e7 / nansum."""
    mat = np.asarray(clr.matrix(balance=weight_arg(weight)).fetch(chrom), dtype=float)
    total = np.nansum(mat)
    if total > 0:
        mat = mat * NUM4NORM / total
    return mat


def calceach(mat, squaresize, resolution):
    """custardpy InsulationScore.calceach, unchanged: for bin i the mean of mat[i-m : i-1, i+1 : i+m] (m = squaresize /
    resolution bins; rows i-m..i-2 and columns i+1..i+m-1, the script's square), 0 within m bins of either end, then
    log1p(value / mean over the chromosome's bins, edge zeros included) and NaN -> 0 (a square holding a masked pixel)."""
    matsize = int(squaresize / resolution)
    n = mat.shape[0]
    array = np.zeros(n)
    for i in range(n):
        if i - matsize < 0 or i + matsize >= n:
            continue
        a = mat[i - matsize: i - 1, i + 1: i + matsize]
        array[i] = a.mean() if a.size > 0 else 0
    ave = np.nanmean(array)
    if ave != 0:
        array = np.log1p(array / ave)
    return np.nan_to_num(array)


def computed_mask(mat, squaresize, resolution):
    """Bins where calceach computed a value: not within m bins of an end and the square holds no NaN pixel. The
    script writes 0 at the others; the light tables give NaN there."""
    matsize = int(squaresize / resolution)
    n = mat.shape[0]
    ok = np.zeros(n, dtype=bool)
    finite = np.isfinite(mat)
    for i in range(n):
        if i - matsize < 0 or i + matsize >= n:
            continue
        a = finite[i - matsize: i - 1, i + 1: i + matsize]
        ok[i] = a.size > 0 and bool(a.all())
    return ok


def multiscale(mat, resolution, max_sqsize=MI_MAX, step=MI_STEP):
    """custardpy MultiInsulationScore: {distance: (score array, computed mask)} for distance = step .. max_sqsize."""
    out = {}
    for i in range(int(max_sqsize / step), 0, -1):
        d = i * step
        out[d] = (calceach(mat, d, resolution), computed_mask(mat, d, resolution))
    return out


def boundary_runs(chrom, starts, resolution, score, threshold):
    """getBoundaryfromInsulationScore: bins with 0 < score < threshold, touching bins merged (bedtools merge -d 1).
    Returns rows (chrom, start, end, n_bins, min_score)."""
    rows = []
    hit = (score > 0) & (score < threshold)
    i, n = 0, len(score)
    while i < n:
        if not hit[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and hit[j + 1] and starts[j + 1] <= starts[j] + resolution + 1:
            j += 1
        rows.append((chrom, int(starts[i]), int(starts[j] + resolution), j - i + 1, float(np.min(score[i:j + 1]))))
        i = j + 1
    return rows


def complement(chrom, length, intervals):
    """bedtools complement -L -g <genome table> for one chromosome that has intervals: the gaps from 0 to the length."""
    rows, pos = [], 0
    for s, e in sorted(intervals):
        if s > pos:
            rows.append((chrom, pos, s))
        pos = max(pos, e)
    if pos < length:
        rows.append((chrom, pos, int(length)))
    return rows


def log1p_matrix(mat):
    """JuicerMatrix.getlog: log1p of the RPM matrix (NaN stays NaN)."""
    return np.log1p(mat)


def log_ratio_stack(reference, samples, smooth=3):
    """custardpy DirectionalRelativeFreq.make3dmatrixRatio: median_filter(log1p(sample) - median_filter(log1p(ref)))."""
    from scipy import ndimage
    ct = ndimage.median_filter(log1p_matrix(reference), smooth)
    return [ndimage.median_filter(log1p_matrix(m) - ct, smooth) for m in samples]


def drf_arrays(mat, resolution, startdistance, distance):
    """custardpy getDirectionalRelativeFreq for strand + and -: per bin the mean of the column below the diagonal
    (+, mat[i+startbin : i+nbin+1, i]) and of the row to the left (-, mat[i, i-nbin : i-startbin+1]); 0 within nbin
    bins of an end. Returns (plus, minus)."""
    n = mat.shape[0]
    plus, minus = np.zeros(n), np.zeros(n)
    nbin = int(distance / resolution)
    startbin = int(startdistance / resolution) + 1
    for i in range(nbin, n - nbin):
        plus[i] = mat[i + startbin: i + nbin + 1, i].mean()
        minus[i] = mat[i, i - nbin: i - startbin + 1].mean()
    return plus, minus


def bins_frame(clr, chrom):
    return clr.bins().fetch(chrom)[['chrom', 'start', 'end']].reset_index(drop=True)


def finite_or_nan(score, mask):
    out = np.asarray(score, dtype=float).copy()
    out[~mask] = np.nan
    return out


def frame(chrom, starts, ends, columns):
    df = pd.DataFrame({'chrom': chrom, 'start': starts, 'end': ends})
    for k, v in columns.items():
        df[k] = v
    return df

"""Insulation strength of an on-diagonal pileup: coolpup.py 1.1.0 lib/numutils.py get_insulation_strength
(amap, ignore_central=0, ignore_diags=2), rewritten in numpy. Diagonals |d| < ignore_diags are set to NaN; with
i = n // 2, intra = nanmean of the two within-side quadrants [:i, :i] and [-i:, -i:], inter = nanmean of the two
cross quadrants [:i, -i:] and [-i:, :i] (the centre row and column belong to neither); the strength is intra / inter,
> 1 when the site separates the contacts on its two sides."""
import numpy as np

IGNORE_DIAGS = 2   # coolpup.py 1.1.0 get_insulation_strength default


def insulation_strength(amap, ignore_diags=IGNORE_DIAGS):
    amap = np.array(amap, dtype=float)
    n = amap.shape[0]
    amap[np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < ignore_diags] = np.nan
    i = n // 2
    intra = np.concatenate([amap[:i, :i].ravel(), amap[-i:, -i:].ravel()])
    inter = np.concatenate([amap[:i, -i:].ravel(), amap[-i:, :i].ravel()])
    if not np.isfinite(intra).any() or not np.isfinite(inter).any():
        return np.nan
    return float(np.nanmean(intra) / np.nanmean(inter))

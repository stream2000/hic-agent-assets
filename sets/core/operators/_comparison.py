"""Shared numerical rules for descriptive scalar and aligned-coordinate comparisons."""
import numpy as np

def ratios(value, base):
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.divide(value, base)
        relative, log2 = ratio - 1, np.log2(ratio)
    return (np.where(np.isfinite(relative), relative, np.nan),
            np.where(np.isfinite(log2), log2, np.nan))


def boundary_difference(aligned, members, baseline):
    return float((aligned[members].mean(axis=1, skipna=False)
                  - aligned[baseline].mean(axis=1, skipna=False)).median())



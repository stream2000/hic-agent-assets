"""drf: CustardPy's directional relative frequency (custardpy 0.9.2 DirectionalRelativeFreq) of each map against one
reference map, and the segments custardpy_differential_DRF writes for a treated group against a control group.

Inputs: maps (group: [{label, path, group}]).
Params: reference_sample, control_samples, treated_samples, distance_min, distance_max, threshold, confidence, weight,
chroms, median_size, rpm_total, block_bins.

Per chromosome and sample (the reference map excluded), as make3dmatrixRatio and getDirectionalRelativeFreq do on
the whole matrix: R = median_filter(log1p(sample_rpm) - median_filter(log1p(reference_rpm), 3), 3); for bin i,
right = mean R[i+sb .. i+nb, i] (the column below the diagonal) and left = mean R[i, i-nb .. i-sb] (sb =
distance_min / bin + 1, nb = distance_max / bin); drf = right - left; bins within nb of an end are 0 in the script
and missing here. The matrices are read in blocks (rows a-2 .. b+nb+2, columns a-nb-2 .. b+2), which gives the
whole-matrix median filter exactly (it reads 5 x 5 inputs), masked pixels included.

Group segments (custardpy_differential_DRF): per bin the treated mean and its t interval (getCI, alpha `confidence`,
over the treated maps' values, missing as 0 as the script fills them) and the control's; a bin is kept when the
intervals are disjoint (or there is no control group) and |treated mean| > threshold; touching kept bins are joined;
maxval is the signed group mean at the bin of largest |mean| over the segment's label slice (start .. end inclusive,
as the script slices).

Outputs: track.tsv (per sample and bin), group_bins.tsv, segments.tsv, summary.tsv (one row per sample)."""
import cooler
import numpy as np
import pandas as pd
from scipy import ndimage, stats

from _custardpy import weight_arg
from _hic import Timer, read_job, select_chroms, write_result


def chrom_total(clr, chrom, balance, block):
    """nansum of the chromosome's full symmetric matrix (JuicerMatrix 'RPM' denominator), read in row blocks."""
    lo, hi = clr.extent(chrom)
    n, total = hi - lo, 0.0
    m = clr.matrix(balance=balance)
    for a in range(0, n, block):
        b = min(n, a + block)
        total += float(np.nansum(m[lo + a:lo + b, lo:hi]))
    return total


def block(clr, chrom, balance, r0, r1, c0, c1, scale):
    lo, _ = clr.extent(chrom)
    x = np.asarray(clr.matrix(balance=balance)[lo + r0:lo + r1, lo + c0:lo + c1], dtype=float)
    return x * scale


def drf_chrom(ref, smp, chrom, balance, res, dmin, dmax, size, blk):
    lo, hi = ref.extent(chrom)
    n = hi - lo
    nb, sb = int(dmax / res), int(dmin / res) + 1
    tot_r, tot_s = chrom_total(ref, chrom, balance, blk), chrom_total(smp, chrom, balance, blk)
    sc_r = 1e7 / tot_r if tot_r > 0 else 1.0
    sc_s = 1e7 / tot_s if tot_s > 0 else 1.0
    right, left = np.full(n, np.nan), np.full(n, np.nan)
    halo = 2
    for a in range(0, n, blk):
        b = min(n, a + blk)
        rows = [i for i in range(a, b) if nb <= i < n - nb]
        if not rows:
            continue
        # rows a..b+nb: right reads the column below the diagonal as the script does (with masked pixels the median
        # filter of the transposed window can differ, so R's symmetry is not used)
        r0, r1 = max(0, a - halo), min(n, b + nb + halo)
        c0, c1 = max(0, a - nb - halo), min(n, b + halo)
        lr = np.log1p(block(ref, chrom, balance, r0, r1, c0, c1, sc_r))
        ls = np.log1p(block(smp, chrom, balance, r0, r1, c0, c1, sc_s))
        rat = ndimage.median_filter(ls - ndimage.median_filter(lr, size), size)
        for i in rows:
            ri, ci = i - r0, i - c0
            right[i] = rat[ri + sb:ri + nb + 1, ci].mean()
            left[i] = rat[ri, ci - nb:ci - sb + 1].mean()
    return right, left


def get_ci(mat, alpha):
    """custardpy_differential_DRF getCI: per column t interval of the mean (missing filled with 0, as the script)."""
    mat = mat.fillna(0)
    valid = mat[~np.isinf(mat)]
    mean = valid.mean()
    sem = valid.std() / np.sqrt(valid.count())
    return stats.t.interval(confidence=alpha, df=mat.count() - 1, loc=mean, scale=sem)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    maps = job['inputs']['maps']
    by = {m['label']: m for m in maps}
    ref_label = p.get('reference_sample')
    if not ref_label or ref_label not in by:
        raise ValueError(f'reference_sample names the map every DRF is relative to (the script\'s first sample); give '
                         f'one of {list(by)}, not {ref_label!r}')
    controls = [str(x) for x in (p.get('control_samples') or [])]
    treated = [str(x) for x in (p.get('treated_samples') or [])] or [l for l in by if l != ref_label and l not in controls]
    unknown = sorted(set(controls + treated) - set(by))
    if unknown:
        raise ValueError(f'samples {unknown} are not among the maps ({list(by)})')
    if ref_label in controls + treated:
        raise ValueError('the reference map cannot also be a control or treated map (the script reads it as the first '
                         'sample only)')
    if not treated:
        raise ValueError('no treated map: give treated_samples, or maps other than the reference and the controls')
    dmin, dmax, size, blk = int(p['distance_min']), int(p['distance_max']), int(p['median_size']), int(p['block_bins'])
    thre, alpha, balance = float(p['threshold']), float(p['confidence']), weight_arg(p['weight'])
    ref = cooler.Cooler(by[ref_label]['path'])
    res = int(ref.binsize)
    if dmin >= dmax:
        raise ValueError(f'distance_min ({dmin}) must be below distance_max ({dmax})')
    coolers = {l: cooler.Cooler(by[l]['path']) for l in controls + treated}
    for l, c in coolers.items():
        if int(c.binsize) != res:
            raise ValueError(f'{l} has {c.binsize} bp bins, the reference {res}')
    chroms = select_chroms(ref, p['chroms'])
    tracks, group_rows, segments = [], [], []
    for chrom in chroms:
        bins = ref.bins().fetch(chrom)[['start', 'end']].reset_index(drop=True)
        n = len(bins)
        # the script's columns are bin index x resolution
        starts = np.arange(n) * res
        vals = {}
        for l, c in coolers.items():
            if c.chromsizes.get(chrom) != ref.chromsizes[chrom]:
                raise ValueError(f'{l}: {chrom} length differs from the reference map')
            right, left = drf_chrom(ref, c, chrom, balance, res, dmin, dmax, size, blk)
            drf = right - left
            vals[l] = drf
            tracks.append(pd.DataFrame({'sample': l, 'condition': by[l].get('group', ''), 'chrom': chrom,
                                        'start': bins.start, 'end': bins.end, 'drf': drf, 'drf_right': right,
                                        'drf_left': left, 'evaluable': np.isfinite(drf)}))
        # the script's matrices: bins within nb of an end are 0 there (np.zeros), a window mean over a masked pixel
        # stays NaN; getCI fills NaN with 0, the group mean and the threshold read them as they are
        nb = int(dmax / res)
        edge = (np.arange(n) < nb) | (np.arange(n) >= n - nb)
        mat = pd.DataFrame({l: np.where(edge, 0.0, vals[l]) for l in vals}).T
        mat.columns = starts
        mt = mat.loc[treated]
        ci_t = get_ci(mt, alpha)
        if controls:
            mc = mat.loc[controls]
            ci_c = get_ci(mc, alpha)
            disjoint = ((ci_c[0] - ci_t[1]) > 0) | ((ci_t[0] - ci_c[1]) > 0)
        else:
            mc, ci_c, disjoint = None, (np.full(n, np.nan), np.full(n, np.nan)), np.full(n, True)
        tmean = mt.mean().to_numpy()
        kept = np.asarray(disjoint) & ((tmean > thre) | (tmean < -thre))
        group_rows.append(pd.DataFrame({'chrom': chrom, 'start': bins.start, 'end': bins.end, 'treated_mean': tmean,
                                        'treated_ci_low': np.asarray(ci_t[0]), 'treated_ci_high': np.asarray(ci_t[1]),
                                        'control_mean': mc.mean().to_numpy() if mc is not None else np.nan,
                                        'control_ci_low': np.asarray(ci_c[0]), 'control_ci_high': np.asarray(ci_c[1]),
                                        'kept': kept}))
        idx = np.flatnonzero(kept)
        if len(idx):
            runs, s = [], idx[0]
            for x, y in zip(idx[:-1], idx[1:]):
                if y != x + 1:
                    runs.append((s, x))
                    s = y
            runs.append((s, idx[-1]))
            for s, e in runs:
                start, end = int(starts[s]), int(starts[e] + res)
                sl = mt.loc[:, start:end].mean()      # the script's label slice (end inclusive)
                k = int(np.argmax(np.abs(sl.to_numpy())))
                segments.append({'chrom': chrom, 'start': start, 'end': end, 'n_bins': int(e - s + 1),
                                 'maxval': float(sl.iloc[k]), 'maxval_abs': float(abs(sl.iloc[k]))})
    track = pd.concat(tracks, ignore_index=True)
    track.to_csv(out / 'track.tsv', sep='\t', index=False, float_format='%.17g')
    pd.concat(group_rows, ignore_index=True).to_csv(out / 'group_bins.tsv', sep='\t', index=False, float_format='%.17g')
    seg = pd.DataFrame(segments, columns=['chrom', 'start', 'end', 'n_bins', 'maxval', 'maxval_abs'])
    seg.to_csv(out / 'segments.tsv', sep='\t', index=False, float_format='%.17g')
    rows = []
    for l in controls + treated:
        t = track.loc[track['sample'].eq(l)]
        v = t.drf[t.evaluable]
        rows.append({'sample': l, 'condition': by[l].get('group', ''), 'role': 'control' if l in controls else 'treated',
                     'reference_sample': ref_label, 'n_evaluable_bins': int(len(v)), 'mean_drf': float(v.mean()),
                     'mean_abs_drf': float(v.abs().mean()), 'sd_drf': float(v.std(ddof=1)) if len(v) > 1 else np.nan})
    pd.DataFrame(rows).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    notes = [f'{len(seg)} segments of the treated group ({", ".join(treated)}) against '
             + (f'the control group ({", ".join(controls)})' if controls else 'no control group (threshold only)')
             + f', each DRF relative to {ref_label}; |treated mean| > {thre} and disjoint {alpha:.0%} intervals per bin '
             '(custardpy_differential_DRF). The intervals are per-bin screens over maps, with no correction for the '
             'number of bins.']
    if len(treated) < 2 or (controls and len(controls) < 2):
        notes.append('a group of one map has no interval (no standard deviation), so no bin can pass the interval '
                     'test; give two or more maps per group')
    facts = {'reference_sample': ref_label, 'control_samples': controls, 'treated_samples': treated, 'bin_size': res,
             'distance_min': dmin, 'distance_max': dmax, 'median_size': size, 'threshold': thre, 'confidence': alpha,
             'weight': 'NONE (stored counts, as CustardPy reads a cooler directly)' if balance is False else balance,
             'chroms': chroms, 'n_segments': int(len(seg)), 'seconds': timer.seconds(),
             'tool': 'custardpy 0.9.2 DirectionalRelativeFreq (make3dmatrixRatio, getDirectionalRelativeFreq) and '
                     'custardpy_differential_DRF (getCI, getDifferentialDRFregions, addmaxval), ported to read coolers '
                     'in row blocks'}
    write_result(job, tables={'track': out / 'track.tsv', 'group_bins': out / 'group_bins.tsv',
                              'segments': out / 'segments.tsv', 'summary': out / 'summary.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()

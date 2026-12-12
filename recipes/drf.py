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

Group segments (custardpy_differential_DRF), one screen per treated group: treated_samples when given, else each
registered condition of the maps other than the reference and the controls (as the script is run once per
perturbation); per bin the treated mean and its t interval (getCI, alpha `confidence`,
over the treated maps' values, missing as 0 as the script fills them) and the control's; a bin is kept when the
intervals are disjoint (or there is no control group) and |treated mean| > threshold; touching kept bins are joined;
maxval is the signed group mean at the bin of largest |mean| over the segment's label slice (start .. end inclusive,
as the script slices).

Weights: NONE reads the stored counts (as the script reads a cooler), any other value is the cooler weight column
(balance=<it>), and juicer_vc_sqrt_mult is Juicer's VC_SQRT, the paper's normalization (Nakato et al. 2023 Methods,
"Hi-C data processing with Juicer"): hic_to_cool carries VC as juicer_vc_mult = 1/VC, and Juicer's VC_SQRT vector is
sqrt(VC) times one constant per chromosome (checked on the RPE .hic files: VC_SQRT^2 / VC constant to 1e-13 on every
chromosome), so the counts times sqrt(juicer_vc_mult) of both bins are VC_SQRT counts up to that constant, which the
per-chromosome scaling to 1e7 removes.

Each (chromosome, map) DRF is one task; the tasks run side by side on the job's processes (`nproc`), so one call
covers the whole genome and the pairs table and the segments read every chromosome.

Outputs: track.tsv (per sample and bin), group_bins.tsv, segments.tsv, summary.tsv (one row per sample), pairs.tsv
(Pearson and Spearman of every two maps' DRF over the bins evaluable in both)."""
from multiprocessing import get_context

import cooler
import numpy as np
import pandas as pd
from scipy import ndimage, stats

from _custardpy import weight_arg
from _hic import Timer, name_map, read_job, select_chroms, write_result


VC_SQRT = 'juicer_vc_sqrt_mult'     # read as the stored counts times sqrt(juicer_vc_mult) of both bins


class Reader:
    """One map's chromosome read with the job's weight: cooler's balance, or the VC_SQRT weights from juicer_vc_mult."""

    def __init__(self, clr, chrom, weight):
        self.lo, self.hi = clr.extent(chrom)
        if weight == VC_SQRT:
            if 'juicer_vc_mult' not in clr.bins().columns:
                raise ValueError(f'weight {VC_SQRT} reads the juicer_vc_mult column hic_to_cool carries from a .hic; '
                                 f'{clr.store} has none (columns {list(clr.bins().columns)})')
            self.w = np.sqrt(np.asarray(clr.bins()[self.lo:self.hi]['juicer_vc_mult'], dtype=float))
            self.m = clr.matrix(balance=False)
        else:
            self.w, self.m = None, clr.matrix(balance=weight_arg(weight))

    def __call__(self, r0, r1, c0, c1):
        x = np.asarray(self.m[self.lo + r0:self.lo + r1, self.lo + c0:self.lo + c1], dtype=float)
        if self.w is not None:
            x = x * np.outer(self.w[r0:r1], self.w[c0:c1])
        return x


def chrom_total(read, n, block):
    """nansum of the chromosome's full symmetric matrix (JuicerMatrix 'RPM' denominator), read in row blocks."""
    total = 0.0
    for a in range(0, n, block):
        b = min(n, a + block)
        total += float(np.nansum(read(a, b, 0, n)))
    return total


def drf_chrom(task):
    ref_path, smp_path, chrom, smp_chrom, weight, res, dmin, dmax, size, blk = task
    ref, smp = Reader(cooler.Cooler(ref_path), chrom, weight), Reader(cooler.Cooler(smp_path), smp_chrom, weight)
    n = ref.hi - ref.lo
    nb, sb = int(dmax / res), int(dmin / res) + 1
    tot_r, tot_s = chrom_total(ref, n, blk), chrom_total(smp, n, blk)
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
        lr = np.log1p(ref(r0, r1, c0, c1) * sc_r)
        ls = np.log1p(smp(r0, r1, c0, c1) * sc_s)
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
    # the treated groups: the maps given (one group), else each registered condition of the other maps its own group,
    # as the script is run once per perturbation (several perturbations averaged bin by bin say where none of them is)
    given = [str(x) for x in (p.get('treated_samples') or [])]
    groups = {'treated': given} if given else {}
    if not given:
        for l in by:
            if l != ref_label and l not in controls:
                groups.setdefault(str(by[l].get('group') or 'treated'), []).append(l)
    treated = [l for members in groups.values() for l in members]
    unknown = sorted(set(controls + treated) - set(by))
    if unknown:
        raise ValueError(f'samples {unknown} are not among the maps ({list(by)})')
    if ref_label in controls + treated:
        raise ValueError('the reference map cannot also be a control or treated map (the script reads it as the first '
                         'sample only)')
    if not treated:
        raise ValueError('no treated map: give treated_samples, or maps other than the reference and the controls')
    dmin, dmax, size, blk = int(p['distance_min']), int(p['distance_max']), int(p['median_size']), int(p['block_bins'])
    thre, alpha, weight = float(p['threshold']), float(p['confidence']), str(p['weight'])
    ref = cooler.Cooler(by[ref_label]['path'])
    res = int(ref.binsize)
    if dmin >= dmax:
        raise ValueError(f'distance_min ({dmin}) must be below distance_max ({dmax})')
    coolers = {l: cooler.Cooler(by[l]['path']) for l in controls + treated}
    for l, c in coolers.items():
        if int(c.binsize) != res:
            raise ValueError(f'{l} has {c.binsize} bp bins, the reference {res}')
    chroms = select_chroms(ref, p['chroms'])
    # a map may name the chromosomes with or without 'chr' (an archived map beside reprocessed ones: '1' and 'chr1');
    # each map is read under its own names, and a length is compared only between matched names
    own, renamed = {}, []
    for l, c in coolers.items():
        names = name_map(chroms, c.chromnames)
        missing = [chrom for chrom in chroms if chrom not in names]
        if missing:
            raise ValueError(f'{l} has no chromosome named like {", ".join(missing)} of the reference map {ref_label} '
                             f'(with or without chr; its names: {", ".join(c.chromnames[:6])}'
                             + (', ...' if len(c.chromnames) > 6 else '') + ')')
        for chrom in chroms:
            if c.chromsizes[names[chrom]] != ref.chromsizes[chrom]:
                raise ValueError(f'{l}: {names[chrom]} is {c.chromsizes[names[chrom]]} bp, {chrom} of the reference map '
                                 f'{ref_label} {ref.chromsizes[chrom]} bp: the maps are on different assemblies')
        own[l] = names
        if any(names[chrom] != chrom for chrom in chroms):
            renamed.append(l)
    tasks = [(by[ref_label]['path'], by[l]['path'], chrom, own[l][chrom], weight, res, dmin, dmax, size, blk)
             for chrom in chroms for l in coolers]
    workers = max(1, min(int(job.get('nproc', 1)), len(tasks)))
    if workers == 1:
        done = [drf_chrom(t) for t in tasks]
    else:
        with get_context('spawn').Pool(workers) as pool:
            done = pool.map(drf_chrom, tasks)
    windows = dict(zip([(chrom, l) for chrom in chroms for l in coolers], done))
    tracks, group_rows, segments = [], [], []
    for chrom in chroms:
        bins = ref.bins().fetch(chrom)[['start', 'end']].reset_index(drop=True)
        n = len(bins)
        # the script's columns are bin index x resolution
        starts = np.arange(n) * res
        vals = {}
        for l in coolers:
            right, left = windows[(chrom, l)]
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
        if controls:
            mc = mat.loc[controls]
            ci_c = get_ci(mc, alpha)
        else:
            mc, ci_c = None, (np.full(n, np.nan), np.full(n, np.nan))
        for group, members in groups.items():
            mt = mat.loc[members]
            ci_t = get_ci(mt, alpha)
            disjoint = (((ci_c[0] - ci_t[1]) > 0) | ((ci_t[0] - ci_c[1]) > 0)) if controls else np.full(n, True)
            tmean = mt.mean().to_numpy()
            kept = np.asarray(disjoint) & ((tmean > thre) | (tmean < -thre))
            group_rows.append(pd.DataFrame({'group': group, 'chrom': chrom, 'start': bins.start, 'end': bins.end,
                                            'treated_mean': tmean, 'treated_ci_low': np.asarray(ci_t[0]),
                                            'treated_ci_high': np.asarray(ci_t[1]),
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
                    segments.append({'group': group, 'chrom': chrom, 'start': start, 'end': end, 'n_bins': int(e - s + 1),
                                     'maxval': float(sl.iloc[k]), 'maxval_abs': float(abs(sl.iloc[k]))})
    track = pd.concat(tracks, ignore_index=True)
    track.to_csv(out / 'track.tsv', sep='\t', index=False, float_format='%.17g')
    pd.concat(group_rows, ignore_index=True).to_csv(out / 'group_bins.tsv', sep='\t', index=False, float_format='%.17g')
    seg = pd.DataFrame(segments, columns=['group', 'chrom', 'start', 'end', 'n_bins', 'maxval', 'maxval_abs'])
    n_segments = seg.group.value_counts().reindex(list(groups), fill_value=0).to_dict()
    group_of = {l: g for g, members in groups.items() for l in members}
    seg.to_csv(out / 'segments.tsv', sep='\t', index=False, float_format='%.17g')
    rows = []
    for l in controls + treated:
        t = track.loc[track['sample'].eq(l)]
        v = t.drf[t.evaluable]
        rows.append({'sample': l, 'condition': by[l].get('group', ''), 'role': 'control' if l in controls else 'treated',
                     'group': group_of.get(l, ''), 'n_segments': n_segments[group_of[l]] if l in group_of else np.nan,
                     'reference_sample': ref_label, 'n_evaluable_bins': int(len(v)), 'mean_drf': float(v.mean()),
                     'mean_abs_drf': float(v.abs().mean()), 'sd_drf': float(v.std(ddof=1)) if len(v) > 1 else np.nan})
    pd.DataFrame(rows).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    # agreement between maps: every pair of DRF tracks over the bins evaluable in both (all relative to one reference)
    wide = track.pivot_table(index=['chrom', 'start'], columns='sample', values='drf', aggfunc='first')
    role = {l: 'control' if l in controls else 'treated' for l in controls + treated}
    pairs = []
    labels = controls + treated
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            both = wide[[a, b]].dropna()
            ok = len(both) > 2 and both[a].std() > 0 and both[b].std() > 0
            pairs.append({'sample_a': a, 'sample_b': b, 'role_a': role[a], 'role_b': role[b],
                          'pair': f'{a} ~ {b}', 'n_bins': int(len(both)),
                          'pearson': float(np.corrcoef(both[a], both[b])[0, 1]) if ok else np.nan,
                          'spearman': float(stats.spearmanr(both[a], both[b]).statistic) if ok else np.nan})
    pd.DataFrame(pairs, columns=['sample_a', 'sample_b', 'role_a', 'role_b', 'pair', 'n_bins', 'pearson', 'spearman']).to_csv(
        out / 'pairs.tsv', sep='\t', index=False, float_format='%.17g')
    cc = [r for r in pairs if r['role_a'] == 'control' and r['role_b'] == 'control' and np.isfinite(r['pearson'])]
    on_data, cc_facts = [], {}
    if cc:
        pvals = np.array([r['pearson'] for r in cc], float)
        svals = np.array([r['spearman'] for r in cc if np.isfinite(r['spearman'])], float)
        cc_facts = {
            'n_control_pairs': len(cc),
            'control_pair_pearson_median': float(np.median(pvals)),
            'control_pair_pearson_min': float(pvals.min()),
            'control_pair_pearson_max': float(pvals.max()),
        }
        if len(svals):
            cc_facts.update(
                control_pair_spearman_median=float(np.median(svals)),
                control_pair_spearman_min=float(svals.min()),
                control_pair_spearman_max=float(svals.max()),
            )
        note = (
            'All tracks share reference_sample, so reference noise can affect their correlations. Compare treated '
            'pairs with these observed control pairs under the same reference: they serve as a held-out '
            'shared-reference baseline only when reference_sample is not built from control_samples; when '
            'reference_sample is pooled from control_samples, those controls also contribute to the reference.'
        )
        if len(cc) == 1:
            sp = f', Spearman rho {svals[0]:.3g}' if len(svals) else ''
            on_data.append(
                f'Control-control correlations (pairs.tsv, 1 pair: {cc[0]["pair"]}, under '
                f'reference_sample={ref_label}): Pearson r {pvals[0]:.3g}{sp}. {note}'
            )
        else:
            sp = (f', Spearman rho median {np.median(svals):.3g} (range {svals.min():.3g} to {svals.max():.3g})'
                  if len(svals) else '')
            on_data.append(
                f'Control-control correlations (pairs.tsv, {len(cc)} pairs among {len(controls)} controls, '
                f'under reference_sample={ref_label}): Pearson r median {np.median(pvals):.3g} '
                f'(range {pvals.min():.3g} to {pvals.max():.3g}){sp}. {note}'
            )
    notes = ['; '.join(f'{n_segments[g]} segments of {g} ({", ".join(m)})' for g, m in groups.items()) + ' against '
             + (f'the control group ({", ".join(controls)})' if controls else 'no control group (threshold only)')
             + f', each DRF relative to {ref_label}; |treated mean| > {thre} and disjoint {alpha:.0%} intervals per bin '
             '(custardpy_differential_DRF, one screen per treated group). The intervals are per-bin screens over maps, '
             'with no correction for the number of bins.']
    if renamed:
        notes.append(f'{", ".join(renamed)} name the chromosomes otherwise than the reference map {ref_label} (with or '
                     'without chr, equal lengths): each was read under its own names; the tables use the reference\'s')
    single = [g for g, m in groups.items() if len(m) < 2] + (['the control group'] if controls and len(controls) < 2 else [])
    if single:
        notes.append(f'{", ".join(single)}: a group of one map has no interval (no standard deviation), so no bin can '
                     'pass the interval test; give two or more maps per group')
    facts = {'reference_sample': ref_label, 'control_samples': controls, 'treated_groups': groups,
             'treated_from': 'treated_samples' if given else 'the registered condition of each other map', 'bin_size': res,
             'distance_min': dmin, 'distance_max': dmax, 'median_size': size, 'threshold': thre, 'confidence': alpha,
             'weight': ('NONE (stored counts, as CustardPy reads a cooler directly)' if weight_arg(weight) is False else
                        'juicer_vc_sqrt_mult (Juicer VC_SQRT: stored counts times sqrt(juicer_vc_mult) of both bins)'
                        if weight == VC_SQRT else weight),
             'chroms': chroms, 'n_segments': n_segments, 'seconds': timer.seconds(),
             **cc_facts, **({'on_these_data': on_data} if on_data else {}),
             'tool': 'custardpy 0.9.2 DirectionalRelativeFreq (make3dmatrixRatio, getDirectionalRelativeFreq) and '
                     'custardpy_differential_DRF (getCI, getDifferentialDRFregions, addmaxval), ported to read coolers '
                     'in row blocks'}
    write_result(job, tables={'track': out / 'track.tsv', 'group_bins': out / 'group_bins.tsv',
                              'segments': out / 'segments.tsv', 'summary': out / 'summary.tsv', 'pairs': out / 'pairs.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()

"""multiscale_insulation: CustardPy's insulation score (custardpy 0.9.2 InsulationScore) of one map at every scale from
100 kb to 1 Mb, its boundaries at one distance (getBoundaryfromInsulationScore) and the domains between them (the
TADs of makeInsulationScore.sh).

Inputs: map (cooler URI at `resolution`).
Params: resolution, distance, threshold, weight, chroms.

Outputs: track.tsv (one row per bin: chrom start end insulation_score evaluable is_boundary), multiscale.tsv (one row
per bin, one score column per distance), boundaries.tsv, domains.tsv, summary.tsv (one row)."""
import cooler
import numpy as np
import pandas as pd

from _custardpy import MI_MAX, MI_STEP, NUM4NORM, boundary_runs, complement, dense_rpm, finite_or_nan, multiscale
from _hic import Timer, read_job, select_chroms, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    res = int(clr.binsize)
    if int(p['resolution']) != res:
        raise ValueError(f'the map has {res} bp bins, not resolution={p["resolution"]}')
    distance, threshold, weight = int(p['distance']), float(p['threshold']), p['weight']
    scales = [d for d in range(MI_STEP, MI_MAX + 1, MI_STEP)]
    if distance not in scales:
        raise ValueError(f'distance must be one of the scales CustardPy computes ({scales}), not {distance}')
    if str(weight).upper() != 'NONE' and weight not in clr.bins().columns:
        raise ValueError(f'the map has no weight column {weight!r} (columns {list(clr.bins().columns)}); balance it, '
                         'name another column (juicer_scale_mult for a converted .hic read as CustardPy reads it with '
                         'SCALE) or give weight=NONE for the stored values')
    chroms = select_chroms(clr, p['chroms'])
    if not chroms:
        raise ValueError(f'chroms={p["chroms"]!r} selects no chromosome of the map ({list(clr.chromnames)[:30]})')
    small = [d for d in scales if d // res < 2]
    tracks, multis, bounds, domains, per_chrom = [], [], [], [], {}
    for chrom in chroms:
        bins = clr.bins().fetch(chrom)[['start', 'end']].reset_index(drop=True)
        mat = dense_rpm(clr, chrom, weight)
        mi = multiscale(mat, res)
        starts = bins.start.to_numpy()
        # CustardPy's bedGraph: start = bin index x resolution, end = start + resolution (not clipped to the length)
        ends = starts + res
        score, mask = mi[distance]
        runs = boundary_runs(chrom, starts, res, score, threshold)
        hit = np.zeros(len(score), dtype=bool)
        for _, s, e, _, _ in runs:
            hit[(starts >= s) & (starts < e)] = True
        tracks.append(pd.DataFrame({'chrom': chrom, 'start': starts, 'end': ends,
                                    'insulation_score': finite_or_nan(score, mask), 'evaluable': mask,
                                    'is_boundary': hit, 'distance_bp': distance}))
        m = pd.DataFrame({'chrom': chrom, 'start': starts, 'end': ends})
        for d in scales:
            m[f'score_{d}'] = finite_or_nan(*mi[d])
        multis.append(m)
        bounds += runs
        doms = complement(chrom, int(clr.chromsizes[chrom]), [(s, e) for _, s, e, _, _ in runs]) if runs else []
        domains += doms
        per_chrom[chrom] = {'bins': int(len(score)), 'evaluable': int(mask.sum()), 'boundaries': len(runs),
                            'domains': len(doms)}
    track = pd.concat(tracks, ignore_index=True)
    track.to_csv(out / 'track.tsv', sep='\t', index=False, float_format='%.17g')
    pd.concat(multis, ignore_index=True).to_csv(out / 'multiscale.tsv', sep='\t', index=False, float_format='%.17g')
    b = pd.DataFrame(bounds, columns=['chrom', 'start', 'end', 'n_bins', 'min_score'])
    b.to_csv(out / 'boundaries.tsv', sep='\t', index=False, float_format='%.17g')
    d = pd.DataFrame(domains, columns=['chrom', 'start', 'end'])
    d['length'] = d.end - d.start
    d.to_csv(out / 'domains.tsv', sep='\t', index=False)
    summary = {'distance_bp': distance, 'threshold': threshold, 'n_evaluable_bins': int(track.evaluable.sum()),
               'mean_score': float(track.insulation_score.mean()), 'n_boundaries': int(len(b)),
               'n_domains': int(len(d)), 'median_domain_length': float(d.length.median()) if len(d) else float('nan')}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    notes = ['CustardPy insulation score (natural log1p of the square mean over the chromosome mean, on the map in '
             'contacts per 1e7), not the cooltools log2 score of insulation_track: the two are on different scales and '
             'the 0.7 boundary threshold applies to this one only']
    if small:
        notes.append(f'scales {small} are under 2 bins of {res} bp: their squares are empty or one pixel wide')
    no_bound = [c for c, v in per_chrom.items() if v['boundaries'] == 0]
    if no_bound:
        notes.append(f'no boundary on {no_bound}: no domain is written for them (bedtools complement -L)')
    facts = {'bin_size': res, 'distance_bp': distance, 'scales_bp': scales, 'threshold': threshold, 'chroms': chroms,
             'weight': 'NONE (stored values)' if str(weight).upper() == 'NONE' else weight, 'rpm_total': NUM4NORM,
             'per_chrom': per_chrom, 'seconds': timer.seconds(),
             'not_computed': 'bins within distance/resolution bins of a chromosome end, and bins whose square holds a '
                             'masked (NaN) pixel, have no score (CustardPy writes 0 there; the chromosome mean the '
                             'score is divided by includes those zeros, as in the script)',
             'tool': 'custardpy 0.9.2 InsulationScore.calceach / MultiInsulationScore (1 Mb, step 100 kb), '
                     'getBoundaryfromInsulationScore, bedtools complement -L (CustardPy 3.6.1 makeInsulationScore.sh), '
                     'ported unchanged to read a cooler'}
    write_result(job, tables={'track': out / 'track.tsv', 'multiscale': out / 'multiscale.tsv',
                              'boundaries': out / 'boundaries.tsv', 'domains': out / 'domains.tsv',
                              'summary': out / 'summary.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

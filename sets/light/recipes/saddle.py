"""compartment_strength: saddle, saddle strength and class contact means of one map (cooltools.expected_cis + saddle).

Inputs: map (cooler URI); track: a table with chrom/start/end and the grouping column (an E1 track: the sample's own,
or a shared baseline so every sample is grouped by the same bins).
Params: chroms, view, weight, classes (corners | sign), n_groups, qrange, corner_fraction, min_diag, track_column,
distance_bands.

Grouping. corners (default): the track, aligned to the map with the map's bad bins masked, is digitized over the
whole view for the genome row and over each region alone for that region's row (mainline T31) into n_groups quantile groups (cooltools digitize, qrange); cooltools adds an out-of-range group on each side,
dropped before the corners are taken (as in the cooltools tutorial); A = the corner_fraction highest groups, B = the
lowest. sign: two classes by the sign of the track (A = value > 0, B = value < 0; 0 or missing = no class), as Gu et al.
2026 class bins by the sign of PC1.

Saddle. cooltools.saddle per region of the view with the same digitized track, summed over regions (the genome-wide
saddle; cooltools sums regions the same way). Expected: expected_cis balanced.avg with the map's balancing ignore_diags;
min_diag (null) = the same ignore_diags. Each distance band [lo, hi) is another pass with min_diag = max(ignore_diags,
ceil(lo / bin)) and max_diag = ceil(hi / bin) - 1 (hi -1 = no limit).

Outputs: strength.tsv (one row, all distances, genome: strength = (AA+BB)/(AB+BA) pixel-weighted (cooltools
saddle_strength), AA, BB, AB, strength_product = AA x BB / AB^2 (Gu 2026)); classes.tsv (per region and band: corner
sums, counts, means, AA/AB, BB/AB, product, strength); saddle.tsv (mean O/E matrix, groups from B to A);
strength_by_extent.tsv (corner ratio at every corner extent); by_chrom.tsv (per chromosome, all
distances, the sum of its regions' own saddles, so a chromosome's corners come from its own quantile groups: strength,
class means, product)."""
import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.saddle import digitize, saddle_strength
from cooltools.lib.common import align_track_with_cooler

from _hic import regions_with_values, Timer, arms_view, read_job, select_chroms, weight_ignore_diags, write_result


def corner_stats(S, C, k):
    """Corner sums, counts and means of an inner (outer groups dropped) saddle; k corner groups per side."""
    n = S.shape[0]
    blocks = {'AA': (slice(n - k, n), slice(n - k, n)), 'BB': (slice(0, k), slice(0, k)), 'AB': (slice(n - k, n), slice(0, k))}
    r = {}
    for name, (a, b) in blocks.items():
        s, c = float(np.nansum(S[a, b])), float(np.nansum(C[a, b]))
        r[f'{name}_sum'], r[f'{name}_count'], r[f'{name}_mean'] = s, c, s / c if c else np.nan
    ab = r['AB_mean']
    has_ab = np.isfinite(ab) and ab != 0
    r['AA_over_AB'] = r['AA_mean'] / ab if has_ab else np.nan
    r['BB_over_AB'] = r['BB_mean'] / ab if has_ab else np.nan
    r['strength_product'] = r['AA_over_AB'] * r['BB_over_AB']
    intra = r['AA_sum'] + r['BB_sum']
    intra_c = r['AA_count'] + r['BB_count']
    r['strength'] = (intra / intra_c) / ab if intra_c and has_ab else np.nan
    return r


def in_regions(frame, regions):
    """Rows of a bin frame (chrom, start, end) that overlap one of the regions (chrom, start, end)."""
    mask = np.zeros(len(frame), dtype=bool)
    chrom, start, end = (frame[c].to_numpy() for c in ('chrom', 'start', 'end'))
    for ch, lo, hi in regions[['chrom', 'start', 'end']].itertuples(index=False, name=None):
        mask |= (chrom == ch) & (start < hi) & (end > lo)
    return mask


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    chroms = select_chroms(clr, p['chroms'])
    view = arms_view(clr, job['references'].get('arms'), chroms, p['view'])
    col = p['track_column']
    track = pd.read_csv(job['inputs']['track'], sep='\t')[['chrom', 'start', 'end', col]].copy()
    track['chrom'] = track.chrom.astype(str)
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    bins['chrom'] = bins.chrom.astype(str)
    track = bins.merge(track, on=['chrom', 'start', 'end'], how='left')
    track = track[track.chrom.isin(chroms)].reset_index(drop=True)
    view, no_track = regions_with_values(view, track, col)
    nproc = int(job.get('nproc', 1))
    ignore_diags = weight_ignore_diags(clr, p['weight'])
    min_diag = ignore_diags if p.get('min_diag') is None else int(p['min_diag'])
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name=p['weight'], ignore_diags=ignore_diags,
                                      smooth=False, nproc=nproc)
    aligned = align_track_with_cooler(track, clr, view_df=view, clr_weight_name=p['weight'], mask_clr_bad_bins=True)
    mode = p['classes']
    value_col = aligned.columns[3]
    # align_track_with_cooler returns every bin of the map whatever the view: bins outside the view are masked first
    aligned[value_col] = aligned[value_col].where(in_regions(aligned, view))
    local = {}
    if mode == 'corners':
        n = int(p['n_groups'])
        dig = digitize(aligned.iloc[:, :4], n, qrange=tuple(p['qrange']), digitized_suffix='.d')[0]
        k = max(1, int(round(float(p['corner_fraction']) * n)))
        if len(view) > 1:
            # a region's own row groups its bins by quantiles over that region only, so it does not move when other
            # chromosomes, arms or homologs are in the view (mainline T31); the genome row keeps the whole-view groups
            for _, region in view.iterrows():
                one = aligned.iloc[:, :4].copy()
                one[value_col] = one[value_col].where(in_regions(one, view[view.name == region['name']]))
                local[region['name']] = digitize(one, n, qrange=tuple(p['qrange']), digitized_suffix='.d')[0]
    elif mode == 'sign':
        n, k = 2, 1
        v = aligned.iloc[:, 3].to_numpy(float)
        codes = np.where(v > 0, 2, np.where(v < 0, 1, -1))
        dig = aligned.iloc[:, :3].copy()
        dig[f'{col}.d'] = pd.Categorical(codes, categories=np.arange(-1, n + 2), ordered=True)
    else:
        raise ValueError(f'classes is corners or sign, got {mode!r}')
    size = int(clr.binsize)
    bands = [[0, -1]] + [list(b) for b in (p.get('distance_bands') or []) if list(b) != [0, -1]]
    rows, genome_full, per_chrom = [], None, {}
    chrom_of = dict(zip(view['name'], view['chrom']))
    for lo, hi in bands:
        lo_d = max(min_diag, -(-int(lo) // size))
        hi_d = -1 if int(hi) < 0 else -(-int(hi) // size) - 1
        tot_S = tot_C = 0
        for _, region in view.iterrows():
            v1 = view[view.name == region['name']].reset_index(drop=True)
            e1 = expected[expected.region1 == region['name']].reset_index(drop=True)

            def one_saddle(groups):
                S, C = cooltools.saddle(clr, e1, groups, 'cis', None, view_df=v1, min_diag=lo_d, max_diag=hi_d,
                                        clr_weight_name=p['weight'], expected_value_col='balanced.avg')
                return S[1:-1, 1:-1], C[1:-1, 1:-1]
            S, C = one_saddle(dig)
            own = one_saddle(local[region['name']]) if region['name'] in local else (S, C)
            rows.append({'region': region['name'], 'low_bp': lo, 'high_bp': hi, **corner_stats(*own, k)})
            tot_S, tot_C = tot_S + S, tot_C + C
            if [lo, hi] == [0, -1]:
                # a chromosome's saddle: the sum of its regions' own saddles (each region grouped by its own quantiles)
                ch = chrom_of[region['name']]
                prev = per_chrom.get(ch)
                per_chrom[ch] = (own[0] + prev[0], own[1] + prev[1], prev[2] + 1) if prev else (own[0], own[1], 1)
        rows.append({'region': 'genome', 'low_bp': lo, 'high_bp': hi, **corner_stats(tot_S, tot_C, k)})
        if [lo, hi] == [0, -1]:
            genome_full = (tot_S, tot_C)
    S, C = genome_full
    by_chrom = pd.DataFrame([{'chrom': ch, 'n_regions': n, **corner_stats(cs, cc, k)}
                             for ch, (cs, cc, n) in per_chrom.items()])
    by_chrom = by_chrom[['chrom', 'n_regions', 'strength', 'AA_mean', 'BB_mean', 'AB_mean', 'strength_product',
                         'AA_count', 'BB_count', 'AB_count']] if len(by_chrom) else by_chrom
    by_chrom.to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.10g')
    classes = pd.DataFrame(rows)
    classes.to_csv(out / 'classes.tsv', sep='\t', index=False, float_format='%.10g')
    g = classes[(classes.region == 'genome') & (classes.low_bp == 0) & (classes.high_bp == -1)].iloc[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        ratios = saddle_strength(S, C)
    ratios[~np.isfinite(ratios)] = np.nan
    row = {'strength': float(ratios[k]) if mode == 'corners' else float(g['strength']),
           'AA': g['AA_mean'], 'BB': g['BB_mean'], 'AB': g['AB_mean'], 'BA': g['AB_mean'],
           'strength_product': g['strength_product'], 'AA_over_AB': g['AA_over_AB'], 'BB_over_AB': g['BB_over_AB'],
           'classes': mode, 'corner_bins': k, 'n_groups': n}
    pd.DataFrame([row]).to_csv(out / 'strength.tsv', sep='\t', index=False, float_format='%.10g')
    with np.errstate(invalid='ignore', divide='ignore'):
        saddle = S / C
    pd.DataFrame(saddle, index=[f'g{i + 1}' for i in range(n)], columns=[f'g{i + 1}' for i in range(n)]).to_csv(
        out / 'saddle.tsv', sep='\t', float_format='%.10g')
    pd.DataFrame({'corner_bins': np.arange(1, n), 'strength': ratios[1:]}).to_csv(
        out / 'strength_by_extent.tsv', sep='\t', index=False, float_format='%.10g')
    facts = {'bin_size': size, 'chroms': chroms, 'n_regions': len(view), 'grouping_track': p.get('grouping'),
             'classes': mode, 'track_bins_with_value': int(track[col].notna().sum()), 'regions_without_track': no_track,
             'ignore_diags': ignore_diags, 'min_diag': min_diag, 'qrange': list(p['qrange']), 'distance_bands': bands,
             'seconds': timer.seconds(),
             'tool': f'cooltools {cooltools.__version__} expected_cis (balanced.avg, ignore_diags {ignore_diags}), digitize '
                     f'over the view for the genome row and over each region alone for its own row, saddle per region summed (min_diag {min_diag}), outer groups dropped; '
                     f'strength = saddle_strength at k={k}'}
    notes = []
    undefined = classes.loc[(~np.isfinite(classes.AB_mean)) | classes.AB_mean.eq(0),
                            ['region', 'low_bp', 'high_bp']].to_dict('records')
    facts['regions_with_undefined_ratios'] = undefined
    if undefined:
        labels = [f'{r["region"]} ({r["low_bp"]}–{r["high_bp"] if r["high_bp"] >= 0 else "end"} bp)'
                  for r in undefined]
        notes.append('A–B mean O/E is zero or missing for ' + ', '.join(labels) + '. Their ratios are missing.')
    if no_track:
        notes.append(f'{len(no_track)} regions have no track values and are left out: ' + ', '.join(no_track))
    write_result(job, tables={'strength': out / 'strength.tsv', 'classes': out / 'classes.tsv', 'saddle': out / 'saddle.tsv',
                              'strength_by_extent': out / 'strength_by_extent.tsv', 'by_chrom': out / 'by_chrom.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()

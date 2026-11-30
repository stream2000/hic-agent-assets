"""decay_slope: the slope of log10 P(s) on log10 s over distance ranges, for one map (cooltools expected_cis +
logbin_expected + combine_binned_expected, then a least-squares line).

Inputs: map. Params: resolution, chroms, weight, slope_ranges, near_band, far_band (see measures/decay_slope.yaml).

expected_cis on whole chromosomes (smooth off) with the ignore_diags the balancing recorded; logbin_expected on
balanced.sum, 10 bins per decade; the n_valid-weighted combined curve and each chromosome's own curve. Range slope =
np.polyfit(log10 s, log10 balanced.avg, 1) over the log bins whose weighted mean distance lies in [lo, hi] (>= 3 bins).
Local slopes = the combined curve's combine_binned_expected derivative. Core set contact_decay.slopes, logic unchanged.
Far/near ratio (_decay.band_ratio): balanced contacts per valid pixel over the far_band diagonals / the same over the
near_band diagonals, combined and per chromosome.

Slope by range: the combined curve's slope over each decade from 10 kb to 10 Mb and each half-decade from
100 kb (FIT_RANGES), beside the call's first range (fit 'range_1', the main reading's); a fixed range equal to it and
one with fewer than 3 log bins are left out.

Outputs: slopes.tsv (region combined and each chromosome, one row per range), slope_by_range.tsv (fit, low_bp,
high_bp, slope, n_points), local.tsv, ratios.tsv (far/near ratio, combined and each chromosome), summary.tsv (one row: the combined slope of each range: slope_1, slope_2, ... with
range_1, range_2, ... and n_points_1, ...; far_near_ratio with near_band and far_band)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, weight_facts, write_result

# the fixed ranges every call fits beside its own first range: decades and the half-decades of the loop and compartment
# scales, (label, low bp, high bp)
FIT_RANGES = [('10kb-100kb', 1e4, 1e5), ('100kb-1Mb', 1e5, 1e6), ('1Mb-10Mb', 1e6, 1e7), ('100kb-300kb', 1e5, 3e5),
              ('300kb-1Mb', 3e5, 1e6), ('1Mb-3Mb', 1e6, 3e6), ('3Mb-10Mb', 3e6, 1e7)]


def by_range(expected, binsize, first, bins_per_decade, ignore_diags):
    """The combined slope over the call's first range (fit 'range_1') and each FIT_RANGES range that differs from it,
    with at least 3 log bins."""
    fixed = [(lab, lo, hi) for lab, lo, hi in FIT_RANGES if (lo, hi) != (float(first[0]), float(first[1]))]
    fits = [('range_1', float(first[0]), float(first[1]))] + fixed
    table, _ = D.range_slopes(expected, binsize, [(lo, hi) for _, lo, hi in fits], bins_per_decade, ignore_diags)
    table = table.loc[table.region.eq('combined')].reset_index(drop=True)
    table.insert(0, 'fit', [lab for lab, _, _ in fits][:len(table)])
    return table.loc[table.n_points.ge(3)].drop(columns='region').reset_index(drop=True)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    ranges = D.check_ranges(p['slope_ranges'], 'slope_ranges')
    (near,), (far,) = D.check_ranges([p['near_band']], 'near_band'), D.check_ranges([p['far_band']], 'far_band')
    if far[0] < near[1]:
        raise ValueError(f'far_band {list(far)} must start at or after near_band {list(near)} ends')
    weight, notes = p['weight'], []
    if weight not in clr.bins().columns:
        # as decay_curve: a map without balancing weights (or weight NONE) gives the slopes of the stored pixel values
        # over possible pairs (cooltools expected_cis clr_weight_name=None, count.sum / count.avg)
        notes.append(f'No {weight!r} column in the map: the slopes and the far/near ratio are of the stored pixel values '
                     'over possible pairs (cooltools expected_cis clr_weight_name=None), not of balanced contacts.')
        weight = None
    ig = D.weight_ignore_diags(clr, weight) if weight else 2  # cooltools expected_cis default
    expected = cooltools.expected_cis(clr, view_df=D.chrom_view(clr, chroms), smooth=False, aggregate_smoothed=False,
                                      ignore_diags=ig, clr_weight_name=weight, nproc=int(job.get('nproc', 1)))
    if weight is None:  # the range and band readers take the balanced.* columns: give them the stored-value sums
        expected = expected.assign(**{'balanced.sum': expected['count.sum'], 'balanced.avg': expected['count.avg']})
    slopes, local = D.range_slopes(expected, clr.binsize, ranges, int(p['bins_per_decade']), ig)
    combined = slopes.loc[slopes.region.eq('combined')].reset_index(drop=True)
    fits = by_range(expected, clr.binsize, ranges[0], int(p['bins_per_decade']), ig)
    ratios = D.band_ratio(expected, clr.binsize, near, far, ig)
    summary = {}
    for i, row in combined.iterrows():
        summary[f'slope_{i + 1}'] = row.slope
        summary[f'range_{i + 1}'] = f'{row.low_bp:.0f}-{row.high_bp:.0f}'
        summary[f'n_points_{i + 1}'] = int(row.n_points)
    whole = ratios.iloc[0]
    summary.update(far_near_ratio=whole.far_near_ratio, near_band=f'{near[0]:.0f}-{near[1]:.0f}',
                   far_band=f'{far[0]:.0f}-{far[1]:.0f}')
    tables = {}
    for name, frame in [('slopes', slopes), ('slope_by_range', fits), ('local', local), ('ratios', ratios),
                        ('summary', pd.DataFrame([summary]))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes += [f'range {r.low_bp:.0f}-{r.high_bp:.0f} bp: {r.n_points} log bins (3 needed), no slope'
              for r in combined.itertuples() if not np.isfinite(r.slope)]
    if not np.isfinite(whole.far_near_ratio):
        notes.append(f'far_near_ratio: no valid pixels in the near band ({whole.n_near_diagonals} diagonals) or the far '
                     f'band ({whole.n_far_diagonals} diagonals) at {clr.binsize} bp bins')
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, weight=p['weight'], ignore_diags=ig,
                 bins_per_decade=int(p['bins_per_decade']), slope_ranges=[list(r) for r in ranges],
                 near_band=list(near), far_band=list(far),
                 counts='balanced' if weight else 'stored values (no weight column)',
                 seconds=timer.seconds(), weights=weight_facts(clr, weight, chroms) if weight else None,
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chrom, smooth off, ignore_diags {ig}), '
                      f'logbin_expected(balanced.sum, {p["bins_per_decade"]} per decade), combine_binned_expected; '
                      'numpy polyfit of log10 P on log10 s')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

"""decay_slope: the slope of log10 P(s) on log10 s over distance ranges, for one map (cooltools expected_cis +
logbin_expected + combine_binned_expected, then a least-squares line).

Inputs: map. Params: resolution, chroms, weight, slope_ranges, near_band, far_band (see measures/decay_slope.yaml).

expected_cis on whole chromosomes (smooth off) with the ignore_diags the balancing recorded; logbin_expected on
balanced.sum, 10 bins per decade; the n_valid-weighted combined curve and each chromosome's own curve. Range slope =
np.polyfit(log10 s, log10 balanced.avg, 1) over the log bins whose weighted mean distance lies in [lo, hi] (>= 3 bins).
Local slopes = the combined curve's combine_binned_expected derivative. Core set contact_decay.slopes, logic unchanged.
Far/near ratio (_decay.band_ratio): balanced contacts per valid pixel over the far_band diagonals / the same over the
near_band diagonals, combined and per chromosome.

Slope by range: the combined curve's slope over each decade from 10 kb to 100 Mb and each half-decade from
100 kb (FIT_RANGES), beside the call's first range (fit 'range_1', the main reading's); a fixed range equal to it, one
ending past the tail start and one with fewer than 3 log bins are left out.

Long slope (slope_long): the combined slope from the end of the library's compartment-scale range (10 Mb) to the tail
start, the same in every call whatever slope_ranges is, so a change past 10 Mb is read even when the ranges stop at
10 Mb; none, with the reason in long_why_empty, when the tail starts at or before 10 Mb or
the span holds fewer than 3 log bins.

Outputs: slopes.tsv (region combined and each chromosome, one row per range), slope_by_range.tsv (fit, low_bp,
high_bp, slope, n_points), local.tsv, ratios.tsv (far/near ratio, combined and each chromosome), summary.tsv (one row: the combined slope of each range: slope_1, slope_2, ... with
range_1, range_2, ... and n_points_1, ...; slope_long with range_long, n_points_long and long_why_empty;
far_near_ratio with near_band and far_band)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, weight_facts, write_result

# the fixed ranges every call fits beside its own first range: decades and the half-decades of the loop and compartment
# scales, (label, low bp, high bp)
FIT_RANGES = [('10kb-100kb', 1e4, 1e5), ('100kb-1Mb', 1e5, 1e6), ('1Mb-10Mb', 1e6, 1e7), ('10Mb-100Mb', 1e7, 1e8),
              ('100kb-300kb', 1e5, 3e5), ('300kb-1Mb', 3e5, 1e6), ('1Mb-3Mb', 1e6, 3e6), ('3Mb-10Mb', 3e6, 1e7),
              ('10Mb-30Mb', 1e7, 3e7), ('30Mb-100Mb', 3e7, 1e8)]
# the library's ranges and bands that `auto` cuts at the tail start: the loop scale and the compartment scale of
# mammalian maps (measures/decay_slope.yaml slope_ranges, near_band, far_band)
LIBRARY_RANGES = [(1e5, 1e6), (1e6, 1e7)]
LIBRARY_NEAR, LIBRARY_FAR = (2e5, 1e6), (2e6, 1e7)
# slope_long starts where the library's compartment-scale range ends and runs to the tail start
LONG_START = LIBRARY_RANGES[-1][1]


tail_start = D.tail_start      # half the N50 of the chosen chromosomes (_decay.tail_start)


def cut(span, cap):
    """span with its upper end cut to cap, or None when it starts at or past cap."""
    return (span[0], min(span[1], cap)) if span[0] < cap else None


def span_text(span):
    return 'none' if span is None else f'{span[0]:.0f}-{span[1]:.0f}'


def by_range(expected, binsize, first, bins_per_decade, ignore_diags, cap):
    """The combined slope over the call's first range (fit 'range_1') and each FIT_RANGES range that differs from it,
    ends at or before the tail start `cap` and has at least 3 log bins."""
    fixed = [(lab, lo, hi) for lab, lo, hi in FIT_RANGES
             if (lo, hi) != (float(first[0]), float(first[1])) and hi <= cap]
    fits = [('range_1', float(first[0]), float(first[1]))] + fixed
    table, _ = D.range_slopes(expected, binsize, [(lo, hi) for _, lo, hi in fits], bins_per_decade, ignore_diags)
    table = table.loc[table.region.eq('combined')].reset_index(drop=True)
    table.insert(0, 'fit', [lab for lab, _, _ in fits][:len(table)])
    return table.loc[table.n_points.ge(3)].drop(columns='region').reset_index(drop=True)


def long_slope(expected, binsize, cap, bins_per_decade, ignore_diags):
    """(slope, span, n_points, why empty) of the combined curve from LONG_START to the tail start `cap`: NaN with the
    reason when the tail starts at or before LONG_START or the span holds fewer than 3 log bins."""
    span = cut((LONG_START, np.inf), cap)
    if span is None:
        return (np.nan, None, 0, f'the tail starts at {cap:.0f} bp (half the N50 of the chosen chromosomes), not past '
                                 f'{LONG_START:.0f} bp')
    table, _ = D.range_slopes(expected, binsize, [span], bins_per_decade, ignore_diags)
    row = next(iter(table.loc[table.region.eq('combined')].itertuples()), None)
    n = int(row.n_points) if row is not None else 0
    if row is None or not np.isfinite(row.slope):
        return np.nan, span, n, f'{n} log bins from {LONG_START:.0f} bp to the tail start {cap:.0f} bp (3 needed)'
    return float(row.slope), span, n, ''


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    cap = tail_start(clr.chromsizes[chroms])
    choices, auto = {}, f'tail start {cap:.0f} bp'
    if p['slope_ranges'] == 'auto':
        wanted = [cut(r, cap) for r in LIBRARY_RANGES]
        if wanted[0] is None:
            raise ValueError(f'slope_ranges=auto: the chromosomes are too short for the library ranges ({auto}, half the N50, below '
                             f'{LIBRARY_RANGES[0][0]:.0f} bp); give slope_ranges below {cap:.0f} bp')
        choices['slope_ranges'] = {'chosen': ', '.join(span_text(r) for r in wanted) + f' ({auto})', 'unit': 'samples'}
    else:
        wanted = D.check_ranges(p['slope_ranges'], 'slope_ranges')
    bands = {}
    for name, library in (('near_band', LIBRARY_NEAR), ('far_band', LIBRARY_FAR)):
        if p[name] == 'auto':
            bands[name] = cut(library, cap)
            choices[name] = {'chosen': span_text(bands[name]) + f' ({auto})', 'unit': 'samples'}
        else:
            (bands[name],) = D.check_ranges([p[name]], name)
    near, far = bands['near_band'], bands['far_band']
    ranges = [r for r in wanted if r is not None]
    if near is not None and far is not None and far[0] < near[1]:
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
    fits = by_range(expected, clr.binsize, ranges[0], int(p['bins_per_decade']), ig, cap)
    # a band that is none (auto past the tail start) is an empty band: no pixels, so the ratio is NaN
    ratios = D.band_ratio(expected, clr.binsize, near or (cap, cap), far or (cap, cap), ig)
    summary, fitted = {}, {(r.low_bp, r.high_bp): r for r in combined.itertuples()}
    for i, span in enumerate(wanted):
        row = fitted.get(span) if span is not None else None
        summary[f'slope_{i + 1}'] = row.slope if row is not None else np.nan
        summary[f'range_{i + 1}'] = span_text(span)
        summary[f'n_points_{i + 1}'] = int(row.n_points) if row is not None else 0
    long, long_span, long_n, long_why = long_slope(expected, clr.binsize, cap, int(p['bins_per_decade']), ig)
    summary.update(slope_long=long, range_long=span_text(long_span), n_points_long=long_n, long_why_empty=long_why)
    whole = ratios.iloc[0]
    summary.update(far_near_ratio=whole.far_near_ratio, near_band=span_text(near), far_band=span_text(far))
    tables = {}
    for name, frame in [('slopes', slopes), ('slope_by_range', fits), ('local', local), ('ratios', ratios),
                        ('summary', pd.DataFrame([summary]))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes += [f'range {r.low_bp:.0f}-{r.high_bp:.0f} bp: {r.n_points} log bins (3 needed), no slope'
              for r in combined.itertuples() if not np.isfinite(r.slope)]
    notes += [f'{name} = auto: the library band starts past the {auto} (half the N50 of the chosen chromosomes): no {name.split("_")[0]} band on these '
              f'chromosomes, so no far_near_ratio; give near_band and far_band below {cap:.0f} bp'
              for name in ('near_band', 'far_band') if bands[name] is None]
    if not np.isfinite(whole.far_near_ratio) and near is not None and far is not None:
        notes.append(f'far_near_ratio: no valid pixels in the near band ({whole.n_near_diagonals} diagonals) or the far '
                     f'band ({whole.n_far_diagonals} diagonals) at {clr.binsize} bp bins')
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, weight=p['weight'], ignore_diags=ig,
                 bins_per_decade=int(p['bins_per_decade']), slope_ranges=[list(r) for r in ranges],
                 near_band=list(near) if near else None, far_band=list(far) if far else None,
                 tail_start_bp=cap, choices=choices,
                 counts='balanced' if weight else 'stored values (no weight column)',
                 seconds=timer.seconds(), weights=weight_facts(clr, weight, chroms) if weight else None,
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chrom, smooth off, ignore_diags {ig}), '
                      f'logbin_expected(balanced.sum, {p["bins_per_decade"]} per decade), combine_binned_expected; '
                      'numpy polyfit of log10 P on log10 s')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

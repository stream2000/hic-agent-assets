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
from _hic import Timer, read_job, select_chroms, split_parts, weight_facts, write_result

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


def by_range(expected, binsize, first, bins_per_decade, ignore_diags, cap, trans):
    """The combined slope over the call's first range (fit 'range_1') and each FIT_RANGES range that differs from it,
    ends at or before the tail start `cap` and has at least 3 log bins."""
    fixed = [(lab, lo, hi) for lab, lo, hi in FIT_RANGES
             if (lo, hi) != (float(first[0]), float(first[1])) and hi <= cap]
    fits = [('range_1', float(first[0]), float(first[1]))] + fixed
    table, _ = D.range_slopes(expected, binsize, [(lo, hi) for _, lo, hi in fits], bins_per_decade, ignore_diags, trans)
    table = table.loc[table.region.eq('combined')].reset_index(drop=True)
    table.insert(0, 'fit', [lab for lab, _, _ in fits][:len(table)])
    return table.loc[table.n_points.ge(3)].drop(columns='region').reset_index(drop=True)


def long_slope(expected, binsize, cap, bins_per_decade, ignore_diags, trans=np.nan):
    """(slope, span, n_points, why empty) of the combined curve from LONG_START to the tail start `cap`: NaN with the
    reason when the tail starts at or before LONG_START or the span holds fewer than 3 log bins."""
    span = cut((LONG_START, np.inf), cap)
    if span is None:
        return (np.nan, None, 0, np.nan, f'the tail starts at {cap:.0f} bp (half the N50 of the chosen chromosomes), not past '
                                 f'{LONG_START:.0f} bp')
    table, _ = D.range_slopes(expected, binsize, [span], bins_per_decade, ignore_diags, trans)
    row = next(iter(table.loc[table.region.eq('combined')].itertuples()), None)
    n = int(row.n_points) if row is not None else 0
    ratio = row.cis_far_over_trans if row is not None else np.nan
    if row is None or not np.isfinite(row.slope):
        return np.nan, span, n, ratio, f'{n} log bins from {LONG_START:.0f} bp to the tail start {cap:.0f} bp (3 needed)'
    return float(row.slope), span, n, ratio, ''


def slope_summary(expected, binsize, ranges, cap, density, ignore_diags, trans):
    slopes, local = D.range_slopes(expected, binsize, [r for r in ranges if r is not None], density,
                                   ignore_diags, trans)
    combined = slopes.loc[slopes.region.eq('combined')]
    summary = {}
    fitted = {(r.low_bp, r.high_bp): r for r in combined.itertuples()}
    for i, span in enumerate(ranges, start=1):
        row = fitted.get(span)
        summary[f'slope_{i}'] = row.slope if row is not None else np.nan
        summary[f'range_{i}'] = span_text(span)
        summary[f'n_points_{i}'] = int(row.n_points) if row is not None else 0
        summary[f'cis_far_over_trans_{i}'] = row.cis_far_over_trans if row is not None else np.nan
    long, span, n, ratio, why = long_slope(expected, binsize, cap, density, ignore_diags, trans)
    summary.update(slope_long=long, range_long=span_text(span), n_points_long=n, cis_far_over_trans_long=ratio,
                   long_why_empty=why)
    return summary, slopes, local


def chromosome_parts(clr, chroms, expected, ranges, near, far, density, ignore_diags, notes):
    parts = split_parts(chroms, map_names=clr.chromnames)
    coverage = {}
    rows = []
    for name, members in parts.items():
        sizes = clr.chromsizes[members]
        part = expected.loc[expected.region1.isin(members)]
        cap = tail_start(sizes)
        spans = [cut(r, cap) if r is not None else None for r in ranges]
        summary, _, _ = slope_summary(part, clr.binsize, spans, cap, density, ignore_diags, np.nan)
        for i, (wanted, span) in enumerate(zip(ranges, spans), start=1):
            reason = ''
            if wanted is not None and span is None:
                reason = f'{name}: range {span_text(wanted)} bp starts at or beyond the part’s tail start ({cap:.0f} bp)'
                notes.append(reason)
            summary[f'slope_{i}_why_empty'] = reason
        spans = [cut(b, cap) if b is not None else None for b in (near, far)]
        a, b = spans
        ratio = D.band_ratio(part, clr.binsize, a or (cap, cap), b or (cap, cap), ignore_diags).iloc[0]
        summary = {k: v for k, v in summary.items() if not k.startswith('cis_far_over_trans_')}
        rows.append(dict(part=name, chroms=','.join(members), **summary, far_near_ratio=ratio.far_near_ratio,
                         near_band=span_text(a), far_band=span_text(b)))
        coverage[name] = D.cis_per_mb(part, sizes)
    reference = coverage.get('autosomes', 0)
    for row in rows:
        row['cis_per_mb_after_diag_filter_vs_autosomes'] = coverage[row['part']] / reference if reference > 0 else np.nan
    return pd.DataFrame(rows)



def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    cap = tail_start(clr.chromsizes[chroms])
    choices, past, auto = {}, [], f'tail start {cap:.0f} bp'
    if p['slope_ranges'] == 'auto':
        wanted = [cut(r, cap) for r in LIBRARY_RANGES]
        if wanted[0] is None:
            raise ValueError(f'slope_ranges=auto: the chromosomes are too short for the library ranges ({auto}, half the N50, below '
                             f'{LIBRARY_RANGES[0][0]:.0f} bp); give slope_ranges below {cap:.0f} bp')
        choices['slope_ranges'] = {'chosen': ', '.join(span_text(r) for r in wanted) + f' ({auto})', 'unit': 'samples'}
    else:
        wanted = D.check_ranges(p['slope_ranges'], 'slope_ranges')
        past = [span_text(r) for r in wanted if r[1] > cap]
        if past:
            chosen = ', '.join(span_text(r) for r in wanted)
            ends = 'ends' if len(past) == 1 else 'end'
            choices['slope_ranges'] = {'chosen': f'{chosen} (yours; {", ".join(past)} {ends} past the {auto})',
                                       'unit': 'samples'}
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
    view = D.chrom_view(clr, chroms)
    nproc = int(job.get('nproc', 1))
    density = int(p['bins_per_decade'])
    expected = cooltools.expected_cis(clr, view_df=view, smooth=False, aggregate_smoothed=False,
                                      ignore_diags=ig, clr_weight_name=weight, nproc=nproc)
    if weight is None:  # the range and band readers take the balanced.* columns
        expected = expected.assign(**{'balanced.sum': expected['count.sum'], 'balanced.avg': expected['count.avg']})
    trans, trans_reason = D.trans_mean(clr, view, weight, nproc)
    summary, slopes, local = slope_summary(expected, clr.binsize, wanted, cap, density, ig, trans)
    combined = slopes.loc[slopes.region.eq('combined')]
    fits = by_range(expected, clr.binsize, ranges[0], density, ig, cap, trans)
    ratios = D.band_ratio(expected, clr.binsize, near or (cap, cap), far or (cap, cap), ig)
    whole = ratios.iloc[0]
    summary.update(far_near_ratio=whole.far_near_ratio, near_band=span_text(near), far_band=span_text(far))
    tables = {}
    frames = [('slopes', slopes), ('slope_by_range', fits), ('local', local), ('ratios', ratios),
              ('summary', pd.DataFrame([summary]))]
    parts = chromosome_parts(clr, chroms, expected, wanted, near, far, density, ig, notes)
    if not parts.empty:
        frames.append(('parts', parts))
    for name, frame in frames:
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
                 tail_start_bp=cap, trans_mean=trans if np.isfinite(trans) else None, choices=choices,
                 counts='balanced' if weight else 'stored values (no weight column)',
                 seconds=timer.seconds(), weights=weight_facts(clr, weight, chroms) if weight else None,
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chrom, smooth off, ignore_diags {ig}), '
                      f'logbin_expected(balanced.sum, {p["bins_per_decade"]} per decade), combine_binned_expected; '
                      'numpy polyfit of log10 P on log10 s')
    observations = []
    if past:
        observations.append(f'The combined fit keeps {", ".join(past)} bp uncut past the tail start ({cap:.0f} bp).')
    if not parts.empty:
        ranges_by_part = parts.set_index('part')
        changed = [key for key in summary if key.startswith('range_') and ranges_by_part[key].ne(summary[key]).any()]
        if changed or past:
            observations.append('Each part in parts.tsv stops at its own tail start (half its chromosome N50).')
        if 'autosomes' in ranges_by_part.index:
            autosomes = ranges_by_part.loc['autosomes']
            differences = [f'{key} {autosomes[key]} vs {summary[key]}' for key in changed if autosomes[key] != summary[key]]
            if differences:
                observations.append('Autosomes vs combined (bp): ' + ', '.join(differences) + '.')
    if trans_reason:
        observations.append(f'{trans_reason} The balanced trans mean and cis/trans ratios are empty.')
    if observations:
        facts['on_these_data'] = observations[0] if len(observations) == 1 else observations
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

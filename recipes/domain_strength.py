"""domain_strength: contacts inside fixed domains against contacts between neighbouring domains at the same distance,
one map.

Inputs: map (cooler URI at `resolution`); domains: a table of intervals (chrom start end; e.g. reference_boundaries'
domains table, TAD calls), or a boundary table with an `evaluable` column (reference_boundaries' boundaries, one
sample's insulation_track): then the domains are the intervals between adjacent boundary starts of a chromosome.
Params: resolution, chroms, view (arms | chrom), weight, ignore_diags.

The balanced map of each view region (a chromosome arm where the assembly has an arm table, else the chromosome;
view=chrom forces chromosomes) over the cis expected of that region (cooltools expected_cis balanced.avg, smooth off,
from the same pixels: _domains.diagonal_expected); domains lie within one region (from boundaries: adjacent starts
within the region; given intervals crossing a region boundary are left out); pixels with j - i >= ignore_diags, the
map's zeros counted. Each chromosome's stored pixels are read once (_domains.chrom_blocks).

- inside_over_between (main): at each distance, the mean O/E of the pixels with both bins in one domain and of the
  pixels with one bin in a domain and the other in the next domain of the region (_domains.matched_sums); the two are
  averaged over the distances weighted by the smaller of their pixel pair counts and divided (_domains.matched). Not
  defined where domains overlap or nest, or where two neighbours share a bin once widened to whole bins
  (_domains.overlapping: empty, with the reason); where the mean between is 0 the two halves stay and the ratio is
  empty (a zero denominator).
- by_distance.tsv: the same ratio and its two halves within bands of distance, with the pixel pairs of each kind;
  the row `all` is the main reading (its halves are left empty: they move with how the distances are weighted).
- domain_score: Krijger's share of a domain's balanced cis contacts that stay inside it (no expected;
  _domains.incident_sums), per domain and its equal-weight mean.
- per domain: intra_domain_oe, the mean O/E of its own pixels (for object_change), and why a domain has no value.
- the selection columns of _selection: how many of the domains were selected on this map (selected_on).

Outputs: domains.tsv (chrom start end region selected_on intra_domain_oe n_valid domain_score not_evaluable),
by_distance.tsv, summary.tsv (one row)."""
import cooler
import numpy as np
import pandas as pd

from _domains import (ALL, BANDS, NESTED, add_sums, bin_span, chrom_blocks, incident_sums, matched, matched_sums,
                      overlapping, prepare, selection)
from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr, used, dom, view, facts, notes = prepare(job)
    size, ig = int(clr.binsize), int(p['ignore_diags'])
    undefined = overlapping(dom, size)               # why inside against between is not defined here, or ''

    def spans_of(region, r0):
        return [bin_span(a.start, a.end, size, r0) for a in dom[dom.region == region.name].itertuples()]

    def blocks_of(region, r0):
        return [(s, s) for s in spans_of(region, r0)]

    def also(region, r0, i, j, v, good, e):
        return None if undefined else matched_sums(i, j, v, good, e, sorted(spans_of(region, r0)), ig)

    rows, score, sums = [], [], None
    for chrom, px, blocks, extra in chrom_blocks(clr, used, view, p['weight'], ig, blocks_of, also):
        spans = []
        for region, found in blocks.items():
            for a, (total, count) in zip(dom[dom.region == region].itertuples(), found):
                rows.append((a.chrom, int(a.start), int(a.end), region, a.selected_on,
                             total / count if count else np.nan, count))
                spans.append(bin_span(int(a.start), int(a.end), size))
            if extra.get(region) is not None:
                sums = add_sums(sums, extra[region])
        score += [(inside / touching if touching > 0 else np.nan) if valid > 0 else np.nan
                  for inside, touching, valid in incident_sums(clr, chrom, spans, p['weight'], ig, px)]
    res = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'region', 'selected_on', 'intra_domain_oe', 'n_valid'])
    res['domain_score'] = np.asarray(score, dtype=float)
    res['not_evaluable'] = np.where(res.n_valid == 0, 'no finite pixel inside the domain after the diagonal mask',
                                    np.where(res.domain_score.isna(), 'no positive cis contact sum touching the domain',
                                             ''))
    res.to_csv(out / 'domains.tsv', sep='\t', index=False, float_format='%.17g')

    # inside against between at matched distance: each band, then every distance (the main reading)
    if undefined:
        why = undefined
    elif sums is None or not len(sums[0]):
        why = 'no region holds a domain'
    else:
        why = ''
    bands = []
    for band, low, high in BANDS + ((ALL, 0, np.inf),):
        ratio, inside, between, n_in, n_between = matched(sums, size, low, high) if not why else (np.nan,) * 5
        if why or np.isfinite(ratio):
            empty = why
        elif np.isfinite(between) and between == 0:
            empty = 'the mean O/E between the domains is 0, so the ratio has a zero denominator'
        else:
            empty = 'no distance in the band has pixels both inside a domain and between two neighbouring domains'
        if band == ALL:
            inside = between = np.nan                     # the halves are read per band only
        bands.append({'band': band, 'inside_over_between': ratio, 'inside_oe': inside, 'between_oe': between,
                      'n_pairs_inside': n_in, 'n_pairs_between': n_between, 'why_empty': empty,
                      'halves_why_empty': empty or ('the two halves move with how the distances are weighted: read '
                                                    'them per band' if band == ALL else '')})
    pd.DataFrame(bands).to_csv(out / 'by_distance.tsv', sep='\t', index=False, float_format='%.17g')
    main_row = bands[-1]

    label = job.get('label') or 'map'
    chosen, sel_facts = selection(dom, label)
    v = res.domain_score.dropna()
    summary = {'inside_over_between': main_row['inside_over_between'], 'inside_over_between_why_empty': main_row['why_empty'],
               'n_pairs_inside': main_row['n_pairs_inside'], 'n_pairs_between': main_row['n_pairs_between'],
               'domain_score': float(v.mean()) if v.size else np.nan, 'n_domains': int(len(res)),
               'n_eligible': int(res.intra_domain_oe.notna().sum()),
               'median_domain_bp': float((res.end - res.start).median()) if len(res) else np.nan, **chosen}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    if undefined:
        notes.append(f'{undefined}: inside_over_between and by_distance.tsv are empty; domain_score and the per-domain '
                     'values are read on each domain\'s own bins' + (' (a contact inside a nested domain counts inside '
                                                                     'the outer one too)' if undefined == NESTED else ''))
    if (res.not_evaluable != '').any():
        notes.append(f'{int((res.not_evaluable != "").sum())} of {len(res)} domains have no value (domains.tsv '
                     'not_evaluable)')
    gaps = 0 if undefined else sum(int((g.start.to_numpy()[1:] > g.end.to_numpy()[:-1]).sum())
                                   for _, g in dom.sort_values(['region', 'start']).groupby('region', sort=False))
    facts.update(sel_facts)
    facts.update({'ignore_diags': ig, 'seconds': timer.seconds(), 'nested': undefined == NESTED,
                  'inside_over_between_undefined': undefined,
                  'neighbours': 'consecutive domains in start order within one view region; '
                                f'{gaps} neighbour pairs with a gap between them',
                  'tool': f'cooler {cooler.__version__} pixels read once per chromosome; cis expected as cooltools '
                          f'expected_cis ({facts["view"]} view, balanced.avg, smooth off; _domains.diagonal_expected); '
                          'O/E per distance inside and between (_domains.matched_sums) and per domain '
                          '(_domains.block_oe); domain_score with scipy.sparse (_domains.incident_sums)'})
    write_result(job, tables={'summary': out / 'summary.tsv', 'by_distance': out / 'by_distance.tsv',
                              'domains': out / 'domains.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

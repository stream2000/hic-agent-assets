"""domain_strength: the mean observed/expected contact inside fixed domains of one map, domains weighted equally.

Inputs: map (cooler URI at `resolution`); domains: a table of intervals (chrom start end; e.g. reference_boundaries'
domains table, TAD calls), or a boundary table with an `evaluable` column (reference_boundaries' boundaries, one
sample's insulation_track): then the domains are the intervals between adjacent boundary starts of a chromosome.
Params: resolution, chroms, view (arms | chrom), weight, ignore_diags.

Per domain (as the reference run): the balanced
map of the view region (a chromosome arm where the assembly has an arm table, else the chromosome; view=chrom forces
chromosomes) divided by the cis expected of that region (cooltools expected_cis balanced.avg, smooth off, computed from
the same pixels: _domains.diagonal_expected); domains lie within one
region (from boundaries: adjacent starts within the region; given intervals crossing a region boundary are left out); the pixels (i, j) of the domain's bins with
j - i >= ignore_diags (the upper triangle of the block), mean of the finite O/E values (the map's zeros counted). Each
chromosome's stored pixels are read once (_domains.chrom_blocks) for the expected, the block sums (block_oe, equal to
the dense region matrix's) and the domain score.

Beside it, from the same pixels and domains: pooled_intra_domain_oe, the mean over all the domains' finite O/E pixels
together (each pixel once, so a long domain weighs by its pixels; as adjacent_domain_contacts' pooled reading), and
domain_score, Krijger's share of a domain's balanced cis contacts that stay inside it (no expected; the same
_domains.incident_sums as the domain_score measure, so its values equal that measure's on the same call).

Outputs: domains.tsv (chrom start end region intra_domain_oe n_valid domain_score), summary.tsv (one row:
intra_domain_oe = equal-weight mean over the domains with a value, median, pooled_intra_domain_oe, domain_score =
equal-weight mean of the scores, n_domains, n_eligible)."""
import cooler
import numpy as np
import pandas as pd

from _domains import bin_span, chrom_blocks, domains_in_view, incident_sums, read_domains, spell
from _hic import Timer, arms_view, read_job, select_chroms, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    if int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the map has {clr.binsize} bp bins, not resolution={p["resolution"]}')
    chroms = select_chroms(clr, p['chroms'])
    table, kind, source = read_domains(job['inputs']['domains'], chroms)
    table, renamed = spell(table, clr.chromnames)
    size, ig = int(clr.binsize), int(p['ignore_diags'])
    table = table[table.chrom.isin(chroms)]
    used = [c for c in chroms if (table.chrom == c).any()]
    if not used:
        raise ValueError(f'no domain or boundary lies on the selected chromosomes {chroms[:10]}; the table has '
                         f'{sorted(table.chrom.unique())[:10]}')
    arms = (job.get('references') or {}).get('arms')
    view = arms_view(clr, arms, used, p['view'])
    # domains within one view region (adjacent boundary starts within each expected view region;
    # given intervals must lie inside one region)
    dom, dropped = domains_in_view(table, kind, view)

    def blocks_of(region, r0):
        return [(s, s) for s in (bin_span(a.start, a.end, size, r0) for a in dom[dom.region == region.name].itertuples())]

    rows, score, pooled_sum, pooled_n = [], [], 0.0, 0
    for chrom, px, sums in chrom_blocks(clr, used, view, p['weight'], ig, blocks_of):
        spans = []
        for region, blocks in sums.items():
            for a, (total, count) in zip(dom[dom.region == region].itertuples(), blocks):
                pooled_sum += total
                pooled_n += count
                rows.append((a.chrom, int(a.start), int(a.end), region, total / count if count else np.nan, count))
                spans.append(bin_span(int(a.start), int(a.end), size))
        # Krijger's domain score on the same domains (as recipes/domain_score.py: whole chromosome, upper triangle)
        score += [inside / touching if valid > 0 and touching > 0 else np.nan
                  for inside, touching, valid in incident_sums(clr, chrom, spans, p['weight'], ig, px)]
    res = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'region', 'intra_domain_oe', 'n_valid'])
    score = np.asarray(score, dtype=float)
    res['domain_score'] = score
    res.to_csv(out / 'domains.tsv', sep='\t', index=False, float_format='%.17g')
    v = res.intra_domain_oe.dropna()
    summary = {'intra_domain_oe': float(v.mean()) if v.size else np.nan, 'median_domain_oe': float(v.median()) if v.size else np.nan,
               'pooled_intra_domain_oe': pooled_sum / pooled_n if pooled_n else np.nan,
               'domain_score': float(np.nanmean(score)) if np.isfinite(score).any() else np.nan,
               'n_domains': int(len(res)), 'n_eligible': int(v.size),
               'median_domain_bp': float((res.end - res.start).median()) if len(res) else np.nan}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    notes = []
    if dropped:
        notes.append(f'{dropped} given domains cross a view region boundary (a centromere with view arms) and are left out')
    view_kind = 'chrom' if (p['view'] == 'chrom' or arms is None) else 'arms'
    facts = {'bin_size': size, 'chroms': used, 'domains_source': source, 'ignore_diags': ig, 'weight': p['weight'],
             'view': view_kind, 'n_regions': int(len(view)), 'n_dropped_crossing': dropped, 'seconds': timer.seconds(),
             'chromosome_names': renamed or 'as given',
             'tool': f'cooler {cooler.__version__} pixels read once per chromosome; cis expected as cooltools expected_cis '
                     f'({view_kind} view, balanced.avg, smooth off; _domains.diagonal_expected); O/E block sums '
                     '(_domains.block_oe); domain_score with scipy.sparse (_domains.incident_sums)'}
    write_result(job, tables={'summary': out / 'summary.tsv', 'domains': out / 'domains.tsv'}, facts=facts, notes=notes)

if __name__ == '__main__':
    main()

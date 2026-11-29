"""domain_strength: the mean observed/expected contact inside fixed domains of one map, domains weighted equally.

Inputs: map (cooler URI at `resolution`); domains: a table of intervals (chrom start end; e.g. reference_boundaries'
domains table, TAD calls), or a boundary table with an `evaluable` column (reference_boundaries' boundaries, one
sample's insulation_track): then the domains are the intervals between adjacent boundary starts of a chromosome.
Params: resolution, chroms, view (arms | chrom), weight, ignore_diags.

Per domain (as the golden reference ref_domain_strength.py, and the old measure_domains for the view): the balanced
map of the view region (a chromosome arm where the assembly has an arm table, else the chromosome; view=chrom forces
chromosomes) divided by the cooltools cis expected of that region (balanced.avg, smooth off); domains lie within one
region (from boundaries: adjacent starts within the region; given intervals crossing a region boundary are left out); the pixels (i, j) of the domain's bins with
j - i >= ignore_diags (the upper triangle of the block), mean of the finite O/E values.

Beside it, from the same pixels and domains: pooled_intra_domain_oe, the mean over all the domains' finite O/E pixels
together (each pixel once, so a long domain weighs by its pixels; as adjacent_domain_contacts' pooled reading), and
domain_score, Krijger's share of a domain's balanced cis contacts that stay inside it (no expected; the same
_domains.incident_sums as the domain_score measure, so its values equal that measure's on the same call).

Outputs: domains.tsv (chrom start end region intra_domain_oe n_valid domain_score), summary.tsv (one row:
intra_domain_oe = equal-weight mean over the domains with a value, median, pooled_intra_domain_oe, domain_score =
equal-weight mean of the scores, n_domains, n_eligible)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

from _domains import bin_span, domains_in_view, expected_curve, incident_sums, read_domains, spell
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
    # domains within one view region (old measure_domains: adjacent boundary starts within each expected view region;
    # given intervals must lie inside one region)
    dom, dropped = domains_in_view(table, kind, view)
    exp = cooltools.expected_cis(clr, view_df=view, ignore_diags=ig, smooth=False, clr_weight_name=p['weight'],
                                 nproc=int(job.get('nproc', 1)))
    rows, pooled_sum, pooled_n = [], 0.0, 0
    for region in view.itertuples():
        mine = dom[dom.region == region.name]
        if not len(mine):
            continue
        r0 = region.start // size
        M = clr.matrix(balance=p['weight']).fetch((region.chrom, region.start, region.end))
        n = M.shape[0]
        e = expected_curve(exp, region.name, n)
        for a in mine.itertuples():
            lo, hi = bin_span(a.start, a.end, size, r0)
            block = M[lo:hi, lo:hi]
            i, j = np.indices(block.shape)
            d = j - i
            with np.errstate(invalid='ignore', divide='ignore'):
                oe = np.where(d >= ig, block / e[np.abs(d)], np.nan)
            f = oe[np.isfinite(oe)]
            pooled_sum += float(f.sum())
            pooled_n += int(f.size)
            rows.append((a.chrom, int(a.start), int(a.end), region.name, float(f.mean()) if f.size else np.nan,
                         int(f.size)))
    res = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'region', 'intra_domain_oe', 'n_valid'])
    # Krijger's domain score on the same domains (as recipes/domain_score.py: whole chromosome, upper triangle)
    score = np.full(len(res), np.nan)
    for chrom, idx in res.groupby('chrom', sort=False).groups.items():
        spans = [bin_span(int(res.at[k, 'start']), int(res.at[k, 'end']), size) for k in idx]
        for k, (inside, touching, valid) in zip(idx, incident_sums(clr, chrom, spans, p['weight'], ig)):
            if valid > 0 and touching > 0:
                score[k] = inside / touching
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
             'tool': f'cooltools {cooltools.__version__} expected_cis ({view_kind} view, balanced.avg, smooth off); '
                     'dense O/E blocks with numpy; domain_score with cooler pixels and scipy.sparse (_domains.incident_sums)'}
    write_result(job, tables={'summary': out / 'summary.tsv', 'domains': out / 'domains.tsv'}, facts=facts, notes=notes)

if __name__ == '__main__':
    main()

"""domain_score: the share of a domain's balanced cis contacts that stay inside it (Krijger et al. 2016), per domain
and averaged over fixed domains with equal weight, one map.

Inputs: map (cooler URI at `resolution`); domains: an interval table or a boundary table (see _domains.py).
Params: resolution, chroms, view (arms | chrom: which region a domain must lie in), weight, ignore_diags.

Per domain (old measure_domains readout domain_score, golden reference ref_classes_domains.py blocks): the balanced
pixels of the whole chromosome, upper triangle, j - i >= ignore_diags, finite values, each pixel once; score = the sum
over pixels with both bins in the domain / the sum over pixels with at least one bin in it. No expected enters it.
A domain without a finite inside pixel or with no positive touching sum has no score (the reason is written).

Outputs: domains.tsv (chrom start end region domain_score inside touching n_valid not_evaluable), summary.tsv (one
row: domain_score = equal-weight mean over the domains with a score, median, n_domains, n_eligible)."""
import numpy as np
import pandas as pd

from _domains import bin_span, incident_sums, nested, prepare
from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr, chroms, dom, view, facts, notes = prepare(job)
    ig, size = int(p['ignore_diags']), int(clr.binsize)
    rows = []
    for chrom, group in dom.groupby('chrom', sort=False):
        spans = [bin_span(a.start, a.end, size) for a in group.itertuples()]
        for a, (inside, touching, valid) in zip(group.itertuples(), incident_sums(clr, chrom, spans, p['weight'], ig)):
            reason = ('no finite intra-domain pixel after the diagonal mask' if valid == 0 else
                      'no positive touching cis contact sum' if not touching > 0 else '')
            rows.append((a.chrom, int(a.start), int(a.end), a.region, inside / touching if not reason else np.nan,
                         inside, touching, valid, reason))
    res = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'region', 'domain_score', 'inside', 'touching',
                                      'n_valid', 'not_evaluable'])
    res.to_csv(out / 'domains.tsv', sep='\t', index=False, float_format='%.17g')
    v = res.domain_score.dropna()
    summary = {'domain_score': float(v.mean()) if v.size else np.nan,
               'median_domain_score': float(v.median()) if v.size else np.nan,
               'n_domains': int(len(res)), 'n_eligible': int(v.size),
               'median_domain_bp': float((res.end - res.start).median()) if len(res) else np.nan}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    if len(res) and not v.size:
        raise ValueError(f'none of the {len(res)} domains has a score (reasons: '
                         f'{res.not_evaluable.value_counts().to_dict()}); check the weight column and the resolution')
    if len(res) - v.size:
        notes.append(f'{len(res) - v.size} of {len(res)} domains have no score (domains.tsv not_evaluable)')
    if nested(dom):
        notes.append('the domains overlap or nest (as Arrowhead calls do); each domain is scored on its own bins, so a '
                     'contact inside a nested domain also counts inside the outer one')
    facts.update({'ignore_diags': ig, 'seconds': timer.seconds(),
                  'score': 'balanced contacts with both bins in the domain / balanced cis contacts with at least one bin '
                           'in it; whole chromosome, upper triangle, j - i >= ignore_diags, each pixel once',
                  'tool': 'cooler Cooler.matrix(balance=weight, as_pixels=True) per chromosome; sums with scipy.sparse'})
    write_result(job, tables={'summary': out / 'summary.tsv', 'domains': out / 'domains.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

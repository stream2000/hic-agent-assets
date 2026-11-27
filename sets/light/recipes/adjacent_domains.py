"""adjacent_domain_contacts: the mean observed/expected contact of the block between each two adjacent fixed domains of
one map (rows in the first domain, columns in the next), on the scale of domain_strength.

Inputs: map (cooler URI at `resolution`); domains: an interval table that does not overlap, or a boundary table (see
_domains.py). Params: resolution, chroms, view (arms | chrom), weight, ignore_diags.

Per pair (old measure_domains readout adjacent, golden reference ref_classes_domains.py blocks): within one view
region, consecutive domains in start order; the balanced map of the region divided by the cooltools cis expected of
that region (balanced.avg, smooth off) at the pixel's diagonal, pixels with j - i >= ignore_diags, mean of the finite
values. Summary: the equal-weight mean over the pairs (each block once) and, beside it, the pooled mean (all blocks'
finite pixels together, each pixel once; the old pooled reading).

Outputs: pairs.tsv (chrom start1 end1 start2 end2 region adjacent_domain_oe n_valid), summary.tsv (one row)."""
import cooltools
import numpy as np
import pandas as pd

from _domains import bin_span, expected_curve, nested, prepare
from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr, chroms, dom, view, facts, notes = prepare(job)
    if nested(dom):
        raise ValueError('the domains overlap or nest (Arrowhead calls do), so "adjacent" is not defined; give a tiling '
                         '(reference_boundaries domains, or a boundary table) or non-overlapping intervals')
    size, ig = int(clr.binsize), int(p['ignore_diags'])
    exp = cooltools.expected_cis(clr, view_df=view, ignore_diags=ig, smooth=False, clr_weight_name=p['weight'],
                                 nproc=int(job.get('nproc', 1)))
    rows, pooled_sum, pooled_n = [], 0.0, 0
    for region in view.itertuples():
        mine = dom[dom.region == region.name].sort_values('start')
        if len(mine) < 2:
            continue
        r0 = region.start // size
        M = clr.matrix(balance=p['weight']).fetch((region.chrom, region.start, region.end))
        e = expected_curve(exp, region.name, M.shape[0])
        doms = list(mine.itertuples())
        for a, b in zip(doms, doms[1:]):
            lo1, hi1 = bin_span(a.start, a.end, size, r0)
            lo2, hi2 = bin_span(b.start, b.end, size, r0)
            i, j = np.meshgrid(np.arange(lo1, hi1), np.arange(lo2, hi2), indexing='ij')
            d = j - i
            with np.errstate(invalid='ignore', divide='ignore'):
                oe = np.where(d >= ig, M[lo1:hi1, lo2:hi2] / e[np.abs(d)], np.nan)
            f = oe[np.isfinite(oe)]
            pooled_sum += float(f.sum())
            pooled_n += int(f.size)
            rows.append((a.chrom, int(a.start), int(a.end), int(b.start), int(b.end), region.name,
                         float(f.mean()) if f.size else np.nan, int(f.size)))
    res = pd.DataFrame(rows, columns=['chrom', 'start1', 'end1', 'start2', 'end2', 'region', 'adjacent_domain_oe',
                                      'n_valid'])
    if not len(res):
        raise ValueError(f'no view region holds two domains ({len(dom)} domains over {len(view)} regions)')
    res.to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.17g')
    v = res.adjacent_domain_oe.dropna()
    if not v.size:
        raise ValueError(f'none of the {len(res)} adjacent pairs has a finite O/E pixel; check the weight column')
    summary = {'adjacent_domain_oe': float(v.mean()), 'median_adjacent_domain_oe': float(v.median()),
               'pooled_adjacent_domain_oe': pooled_sum / pooled_n, 'n_pairs': int(len(res)), 'n_eligible': int(v.size),
               'n_pixels': pooled_n}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    if len(res) - v.size:
        notes.append(f'{len(res) - v.size} of {len(res)} adjacent pairs have no finite O/E pixel')
    facts.update({'ignore_diags': ig, 'seconds': timer.seconds(),
                  'pairs': 'consecutive domains in start order within one view region (a gap between them is allowed)',
                  'tool': f'cooltools {cooltools.__version__} expected_cis ({facts["view"]} view, balanced.avg, smooth '
                          'off); dense O/E blocks with numpy'})
    write_result(job, tables={'summary': out / 'summary.tsv', 'pairs': out / 'pairs.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

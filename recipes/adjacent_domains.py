"""adjacent_domain_contacts: the mean observed/expected contact of the block between each two adjacent fixed domains of
one map (rows in the first domain, columns in the next), on the scale of domain_strength.

Inputs: map (cooler URI at `resolution`); domains: an interval table that does not overlap, or a boundary table (see
_domains.py). Params: resolution, chroms, view (arms | chrom), weight, ignore_diags.

Per pair: within one view
region, consecutive domains in start order; the balanced map of the region divided by the cis expected of that region
(cooltools expected_cis balanced.avg, smooth off, from the same pixels: _domains.diagonal_expected) at the pixel's
diagonal, pixels with j - i >= ignore_diags, mean of the finite
values (the map's zeros counted; summed from the chromosome's pixels read once, _domains.chrom_blocks and block_oe, equal to the dense
matrix's). Summary: the equal-weight mean over the pairs (each block once) and, beside it, the pooled mean (all blocks'
finite pixels together, each pixel once).

Outputs: pairs.tsv (chrom start1 end1 start2 end2 region adjacent_domain_oe n_valid), summary.tsv (one row)."""
import cooler
import numpy as np
import pandas as pd

from _domains import bin_span, chrom_blocks, nested, prepare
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
    def pairs(region):
        return list(dom[dom.region == region].sort_values('start').itertuples())

    def blocks_of(region, r0):
        doms = pairs(region.name)
        return [(bin_span(a.start, a.end, size, r0), bin_span(b.start, b.end, size, r0)) for a, b in zip(doms, doms[1:])]

    rows, pooled_sum, pooled_n = [], 0.0, 0
    for _, _, sums in chrom_blocks(clr, chroms, view, p['weight'], ig, blocks_of):
        for region, blocks in sums.items():
            doms = pairs(region)
            for (a, b), (total, count) in zip(zip(doms, doms[1:]), blocks):
                pooled_sum += total
                pooled_n += count
                rows.append((a.chrom, int(a.start), int(a.end), int(b.start), int(b.end), region,
                             total / count if count else np.nan, count))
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
                  'tool': f'cooler {cooler.__version__} pixels read once per chromosome; cis expected as cooltools '
                          f'expected_cis ({facts["view"]} view, balanced.avg, smooth off; _domains.diagonal_expected); '
                          'O/E block sums (_domains.block_oe)'})
    write_result(job, tables={'summary': out / 'summary.tsv', 'pairs': out / 'pairs.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

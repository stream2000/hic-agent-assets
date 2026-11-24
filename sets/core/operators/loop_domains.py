"""Loop domains: the domains whose corner carries a loop peak, and the loops that sit at a domain corner.

Rao et al. 2014 (Cell 159:1665, Extended Experimental Procedures) and Rao et al. 2017 (Cell 171:305, STAR Methods
"Evaluation of loops and loop domains"): "loop-domain pairs where the peak pixel was within the smaller of 50kb or 0.2
of the length of the domain at the corner of the domain". A domain [start, end) and a loop (anchor bins
[start1, end1), [start2, end2), cis) are a pair when, on each axis, the corner coordinate lies within the tolerance of
the loop's anchor bin: the distance from the domain start to the first anchor bin and from the domain end to the
second (0 when the coordinate falls inside the bin) are both at most min(max_offset_bp, length_fraction x domain
length). The papers state the rule on the peak pixel and the corner without saying which pixel edge is measured;
measuring to the bin interval is this library's reading (a corner on the peak pixel's own bin is distance 0).

Outputs: loops, the loops that pair with at least one domain (each once, in input order, with the number of domains
and the nearest domain's coordinates), a loop set for loop_apa / loop_strength; domains, the domains that pair with at
least one loop (each once, with the number of loops), a TAD set for the domain readouts and pileups; summary, the
counts. Nothing is measured on a map."""
import numpy as np
import pandas as pd

from ._chromnames import key as _key
from ._common import COORDS, outputs, read_table, write_table
from .loop_detector import detector_of
from .overview_science import BEDPE


def gap(point, start, end):
    """Distance from a coordinate to a bin [start, end): 0 inside it."""
    return np.maximum(0, np.maximum(start - point, point - end))


def pairs(domains, loops, max_offset_bp, length_fraction):
    """(domain index, loop index, offset1, offset2, tolerance) of every loop-domain pair."""
    rows = []
    loops = loops.assign(_key=loops.chrom1.map(_key))
    for chrom, part in domains.assign(_key=domains.chrom.map(_key)).groupby('_key', sort=False):
        cand = loops.loc[loops._key.eq(chrom)]
        if not len(cand):
            continue
        s1, e1 = cand.start1.to_numpy(), cand.end1.to_numpy()
        s2, e2 = cand.start2.to_numpy(), cand.end2.to_numpy()
        for i, d in part.iterrows():
            tol = min(float(max_offset_bp), float(length_fraction) * float(d.end - d.start))
            o1, o2 = gap(d.start, s1, e1), gap(d.end, s2, e2)
            hit = (o1 <= tol) & (o2 <= tol)
            rows += [(i, j, int(a), int(b), tol) for j, a, b in zip(cand.index[hit], o1[hit], o2[hit])]
    return pd.DataFrame(rows, columns=['domain', 'loop', 'offset1_bp', 'offset2_bp', 'tolerance_bp'])


def run(ctx, inputs, params):
    dom_obj, loop_obj = inputs['domains'][0], inputs['loops'][0]
    domains = read_table(dom_obj.path)[0][COORDS].copy()
    domains['chrom'] = domains.chrom.astype(str)
    domains = domains.astype({'start': 'int64', 'end': 'int64'}).drop_duplicates().reset_index(drop=True)
    loops = read_table(loop_obj.path)[0].copy()
    loops[['chrom1', 'chrom2']] = loops[['chrom1', 'chrom2']].astype(str)
    loops = loops.loc[loops.chrom1.map(_key).eq(loops.chrom2.map(_key))].reset_index(drop=True)
    if params['length_fraction'] <= 0 or params['max_offset_bp'] < 0:
        raise ValueError('loop_domains needs length_fraction > 0 and max_offset_bp >= 0')
    found = pairs(domains, loops, params['max_offset_bp'], params['length_fraction'])
    # the nearest domain of each loop (smallest summed offset, then the shorter domain)
    found['length'] = (domains.end - domains.start).to_numpy()[found.domain.to_numpy()] if len(found) else []
    nearest = (found.assign(total=found.offset1_bp + found.offset2_bp)
               .sort_values(['loop', 'total', 'length', 'domain'], kind='stable').drop_duplicates('loop'))
    kept = loops.loc[sorted(set(found.loop))].copy()
    near = nearest.set_index('loop')
    kept['n_domains'] = found.groupby('loop').size().reindex(kept.index).to_numpy()
    kept['domain_start'] = domains.start.to_numpy()[near.domain.reindex(kept.index).to_numpy(int)] if len(kept) else []
    kept['domain_end'] = domains.end.to_numpy()[near.domain.reindex(kept.index).to_numpy(int)] if len(kept) else []
    kept = kept.reset_index(drop=True)
    pd_dom = domains.loc[sorted(set(found.domain))].copy()
    pd_dom['n_loops'] = found.groupby('domain').size().reindex(pd_dom.index).to_numpy()
    pd_dom = pd_dom.reset_index(drop=True)
    rule = (f"Rao 2014/2017: the loop's anchor bins within min({int(params['max_offset_bp'])} bp, "
            f"{params['length_fraction']} x domain length) of the domain start and end (distance to the bin, 0 inside)")
    domain_bin_size = (dom_obj.facts.get('binning') or {}).get('bin_size')
    loop_bin_size = (loop_obj.facts.get('binning') or {}).get('bin_size')
    derivation = dict(domain_bin_size_bp=domain_bin_size, loop_bin_size_bp=loop_bin_size, method='loop domains', rule=rule, max_offset_bp=int(params['max_offset_bp']),
                      length_fraction=float(params['length_fraction']), domains=dom_obj.object_id,
                      loops=loop_obj.object_id, n_domains_in=len(domains), n_loops_in=len(loops),
                      n_pairs=len(found), n_loop_domains=len(pd_dom), n_corner_loops=len(kept))
    # the loops and domains keep what their sets say of themselves (detector, called_on, sample); the derivation says
    # which corner rule picked them
    loop_facts = dict(loop_obj.facts, derivation=dict(derivation, source=loop_obj.facts.get('derivation')))
    dom_facts = dict(dom_obj.facts, derivation=dict(derivation, source=dom_obj.facts.get('derivation')))
    where = 'result/loop_domains/'
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    loop_path = write_table(ctx, where + 'loops.parquet', kept, loop_facts, tsv=True)
    kept[BEDPE].to_csv(ctx.staging / where / 'loops.bedpe', sep='\t', index=False, header=False)
    dom_path = write_table(ctx, where + 'domains.parquet', pd_dom, dom_facts, tsv=True)
    # which caller made the loops the corners were matched to, and how many calls and loop domains came of them: two
    # loop-domain sets of one run (domains matched to dots calls, to HiCCUPS calls) are different sets of domains
    caller = detector_of(loop_obj.facts)
    summary = pd.DataFrame([dict(metric=m, value=v) for m, v in (
        ('domains', len(domains)), ('loops', len(loops)), ('loop_domain_pairs', len(found)),
        ('loop_domains', len(pd_dom)), ('corner_loops', len(kept)),
        ('loop_domain_fraction', len(pd_dom) / len(domains) if len(domains) else np.nan),
        ('corner_loop_fraction', len(kept) / len(loops) if len(loops) else np.nan))]).assign(
        rule=rule, caller=caller, n_calls=len(loops), n_domains=len(pd_dom))
    key = params.get('result_key') or 'summary'
    sum_path = write_table(ctx, where + key + '.parquet', summary, derivation, tsv=True)
    write_table(ctx, where + 'pairs.parquet', found.drop(columns='length'), derivation, tsv=True)
    return outputs({'loops': loop_path, 'domains': dom_path, 'summary': sum_path},
                   facts={'loops': loop_facts, 'domains': dom_facts, 'summary': derivation},
                   stats={'n_loop_domains': len(pd_dom), 'n_corner_loops': len(kept),
                          'settings': {'domain_bin_size_bp': domain_bin_size, 'loop_bin_size_bp': loop_bin_size}})

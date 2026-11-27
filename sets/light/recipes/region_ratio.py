"""contact_map_ratio: the log2 ratio of each condition's contact map of a region over the reference condition's.

Inputs: maps [{label, path, group}]. Params: region, region2, resolution, normalization, values, reference_condition,
pseudocount, median_filter, ratio_limit, equal_depth, depth_seed, figure (see measures/contact_map_ratio.yaml).

The maps are those of contact_map (replicates merged and rebalanced per condition; equal_depth draws them to the lowest
cis contacts). values observed: each dense map is scaled to contacts per 10 million on the region's chromosome
(CustardPy JuicerMatrix "RPM": x 1e7 / the chromosome matrix nansum), then log2((a + p) / (b + p)) pixel by pixel with
p = pseudocount in those units (CustardPy drawSquareRatioPair: log1p, p = 1); values oe: each map over its own cis
expected first, p in O/E units. a = the condition's map, b = the reference's. Optional square median filter.
Core set condition_region_maps (ratio_table, _dense), logic unchanged.

Outputs: ratios.tsv (condition, map, reference, chrom1..end2, value = log2 ratio, value_a, value_b), maps.tsv,
draws.tsv (equal_depth only), ratio_map.png."""
import cooler
import numpy as np
import pandas as pd

import _maps as M
from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    if p['values'] not in ('observed', 'oe'):
        raise ValueError(f"values is observed or oe, got {p['values']!r}")
    maps, draws, chroms, sizes, first, second = M.condition_maps(job, out, p)
    conditions = [m['condition'] for m in maps]
    control = p['reference_condition']
    if control is None:
        raise ValueError(f'give reference_condition= (one of {conditions}): the map every other condition is divided by')
    if control not in conditions:
        raise ValueError(f'reference_condition {control!r} is not among the conditions of the maps given: {conditions}')
    if len(maps) < 2:
        raise ValueError('a ratio map needs maps of at least two conditions')
    dense = {}
    for m in maps:
        clr = cooler.Cooler(m['uri'])
        table = M.map_expected(clr, [first[0]], m['weight'], int(job.get('nproc', 1)))[0] if p['values'] == 'oe' else None
        dense[m['label']] = M.dense(clr, m['weight'], first, second, table)
    ref = next(m for m in maps if m['condition'] == control)
    binsize = int(cooler.Cooler(ref['uri']).binsize)
    rows, panels = [], []
    for m in maps:
        if m['condition'] == control:
            continue
        t = M.ratio_table(dense[m['label']], dense[ref['label']], first, second, binsize, sizes, float(p['pseudocount']),
                          int(p['median_filter']))
        rows.append(t.assign(condition=m['condition'], map=m['label'], reference_condition=control, reference_map=ref['label']))
        panels.append((f'{m["condition"]} / {control}', t))
    ratios = pd.concat(rows, ignore_index=True)
    ratios = ratios[['condition', 'map', 'reference_condition', 'reference_map', *M.COLUMNS, 'value_a', 'value_b']]
    ratios.to_csv(out / 'ratios.tsv', sep='\t', index=False, na_rep='NaN', float_format='%.17g')
    M.maps_table(maps).to_csv(out / 'maps.tsv', sep='\t', index=False)
    tables = {'ratios': out / 'ratios.tsv', 'maps': out / 'maps.tsv'}
    if draws:
        pd.DataFrame(draws).to_csv(out / 'draws.tsv', sep='\t', index=False)
        tables['draws'] = out / 'draws.tsv'
    files = {}
    if p['figure']:
        import _mapplot as P
        P.draw([(lab, P.to_dense(t, first, second, binsize, first == second)) for lab, t in panels], out / 'ratio_map.png',
               f'log2 ratio, {p["region"]} ({binsize} bp, {p["values"]})', 'ratio', float(p['ratio_limit']))
        files['figure'] = out / 'ratio_map.png'
    summary = []
    for cond, part in ratios.groupby('condition', sort=False):
        v = part.value.to_numpy()
        summary.append(f'{cond} / {control}: {np.isfinite(v).sum()} pixels, median log2 ratio {np.nanmedian(v):.3f}')
    notes = summary + [f'{m["label"]}: {m["how"]}; {m["cis_contacts"]:,} raw cis contacts on {", ".join(chroms)}' for m in maps]
    if not p['equal_depth']:
        depths = [m['cis_contacts'] for m in maps]
        notes.append(f'maps at full depth (equal_depth off): cis contacts differ up to {max(depths) / max(min(depths), 1):.2f}-fold; '
                     'the RPM scaling corrects the total, not the sparsity of the shallower map')
    facts = dict(region=p['region'], region2=p.get('region2') or p['region'], bin_size=binsize, values=p['values'],
                 normalization=p['normalization'], reference_condition=control, pseudocount=float(p['pseudocount']),
                 ratio_per=M.PER if p['values'] == 'observed' else None, median_filter=int(p['median_filter']),
                 equal_depth=bool(p['equal_depth']), seconds=timer.seconds())
    M.clean(job.get('tmp', out))
    write_result(job, tables=tables, files=files, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

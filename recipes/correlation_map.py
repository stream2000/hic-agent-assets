"""contact_correlation_map: the Pearson correlation map of a region per condition (Lieberman-Aiden et al. 2009 Fig. 3).

Inputs: maps [{label, path, group}]. Params: region, region2, resolution, normalization, max_pearson_bins,
equal_depth, depth_seed, figure (see measures/contact_correlation_map.yaml).

The maps are those of contact_map (replicates merged and rebalanced per condition). Per map: the observed / expected of
the region's whole chromosome (its own cis expected, balanced.avg, the balancing's ignore_diags masked) and the Pearson
correlation between rows of it over the columns where both rows are finite (at least 3); the entries of the region pair
are written. Core set cooler_region_matrix (values pearson), logic unchanged.

Outputs: pixels.tsv (map, condition, chrom1..end2, value = Pearson r), maps.tsv, draws.tsv (equal_depth only),
correlation_map.png."""
import cooler
import pandas as pd

import _maps as M
from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    maps, draws, chroms, sizes, first, second = M.condition_maps(job, out, p, libraries=True)
    tables, panels, rows_used = [], [], {}
    for m in maps:
        clr = cooler.Cooler(m['uri'])
        table, column, ignore = M.map_expected(clr, [first[0]], m['weight'], int(job.get('nproc', 1)))
        pix, n_rows = M.pearson_pixels(clr, m['weight'], first, second, table, int(p['max_pearson_bins']))
        if pix.empty:
            raise ValueError(f'the O/E of {first[0]} in {m["label"]} gives no finite correlation for {p["region"]}')
        rows_used[m['label']] = {'correlated_rows': n_rows, 'expected_ignore_diags': ignore, 'n_pixels': len(pix)}
        tables.append(pix.assign(map=m['label'], condition=m['condition']))
        panels.append((f'{m["condition"]} ({m["label"]})', pix))
    pixels = pd.concat(tables, ignore_index=True)[['map', 'condition', *M.COLUMNS]]
    pixels.to_csv(out / 'pixels.tsv', sep='\t', index=False, na_rep='NaN', float_format='%.17g')
    M.maps_table(maps, rows_used).to_csv(out / 'maps.tsv', sep='\t', index=False)
    tables_out = {'pixels': out / 'pixels.tsv', 'maps': out / 'maps.tsv'}
    if draws:
        pd.DataFrame(draws).to_csv(out / 'draws.tsv', sep='\t', index=False)
        tables_out['draws'] = out / 'draws.tsv'
    binsize = int(cooler.Cooler(maps[0]['uri']).binsize)
    files = {}
    if p['figure']:
        import _mapplot as P
        P.draw([(lab, P.to_dense(t, first, second, binsize, first == second)) for lab, t in panels],
               out / 'correlation_map.png', f'Pearson correlation of O/E rows, {p["region"]} ({binsize} bp)', 'pearson')
        files['figure'] = out / 'correlation_map.png'
    notes = [f'{m["label"]}: {m["how"]}; {m["cis_contacts"]:,} raw cis contacts on {", ".join(chroms)}' for m in maps]
    if len(maps) > 1 and not p['equal_depth']:
        depths = [m['cis_contacts'] for m in maps]
        notes.append(f'maps at full depth (equal_depth off): cis contacts differ up to {max(depths) / max(min(depths), 1):.2f}-fold; '
                     'a correlation of sparse rows rises with depth, so equal_depth=true is the reading for comparing maps')
    facts = dict(region=p['region'], region2=p.get('region2') or p['region'], bin_size=binsize,
                 normalization=p['normalization'], equal_depth=bool(p['equal_depth'] and len(maps) > 1),
                 correlation_window=f'{first[0]} (whole chromosome)', seconds=timer.seconds())
    M.clean(job.get('tmp', out))
    write_result(job, tables=tables_out, files=files, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

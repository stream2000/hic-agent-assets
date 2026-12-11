"""contact_map: the contact map of one region (or region pair) per condition, as a pixel table and a figure.

Inputs: maps [{label, path, group}] (group = condition). Params: region, region2, resolution, normalization, values,
equal_depth, depth_seed, figure, shape (see measures/contact_map.yaml).

Per condition, two or more replicates have their raw counts summed and the sum rebalanced like the first replicate
(cooler.merge_coolers + cooler.balance_cooler, max_iters 2000); one sample is its own map. With equal_depth every map is
drawn per chromosome to the lowest cis contacts among the maps on the region's chromosomes (cooltools sample, one
seed) and rebalanced cis. Pixels: cooler's matrix fetch of the region pair (stored upper triangle, non-empty pixels):
raw count (NONE), balanced value, or that over the map's own cis expected (values oe). Core set condition_region_maps
and cooler_region_matrix, logic unchanged.

region genome: every chromosome of `chroms`, cis and trans, as one genome-wide map (cooler matrix fetch of every
chromosome pair, stored upper triangle); observed values only (balanced or raw), no equal-depth draw; maps.tsv gives the
cis contacts over the chosen chromosomes. For a coarse layer (whole-genome heatmaps).

Outputs: pixels.tsv (map, condition, chrom1..end2, value), maps.tsv (one row per map: members, how it was made, cis
contacts on the region's chromosomes), draws.tsv (equal_depth only), region_map.png."""
import cooler
import numpy as np
import pandas as pd

import _maps as M
from _hic import Timer, read_job, select_chroms, write_result


def genome_pixels(clr, norm, chroms):
    """Stored upper-triangle pixels of every pair of the chosen chromosomes (map order), raw or balanced."""
    balance = False if norm == 'NONE' else norm
    order = [c for c in clr.chromnames if c in chroms]
    parts = []
    for i, c1 in enumerate(order):
        for c2 in order[i:]:
            px = clr.matrix(balance=balance, as_pixels=True, join=True).fetch(c1, c2)
            value = px['count'].astype('float64').to_numpy() if norm == 'NONE' else px['balanced'].to_numpy()
            frame = px[M.COLUMNS[:-1]].copy()
            frame['value'] = np.asarray(value, dtype='float64')
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def genome_dense(clr, frame, chroms):
    """The genome-wide matrix of the chosen chromosomes (symmetric), for the figure."""
    bins = clr.bins()[:][['chrom', 'start']]
    bins = bins[bins.chrom.isin(chroms)].reset_index(drop=True)
    index = {(c, int(s)): k for k, (c, s) in enumerate(zip(bins.chrom.astype(str), bins.start))}
    m = np.full((len(bins), len(bins)), np.nan)
    i = np.array([index[(c, int(s))] for c, s in zip(frame.chrom1.astype(str), frame.start1)], dtype=int)
    j = np.array([index[(c, int(s))] for c, s in zip(frame.chrom2.astype(str), frame.start2)], dtype=int)
    m[i, j] = frame.value.to_numpy()
    m[j, i] = frame.value.to_numpy()
    return m


def genome(job, out, p, timer):
    if p['values'] != 'observed':
        raise ValueError('region genome draws observed values (balanced or raw); an O/E map is per chromosome (give a region)')
    if p['equal_depth']:
        raise ValueError('region genome has no equal-depth draw; maps.tsv gives each map\'s cis contacts')
    if p.get('shape') == 'triangle':
        raise ValueError('region genome is drawn square (shape square): a triangle is for one region')
    first_clr = cooler.Cooler(job['inputs']['maps'][0]['path'])
    chroms = select_chroms(first_clr, p['chroms'])
    if not chroms:
        raise ValueError(f"chroms {p['chroms']!r} selects no chromosome of the map; give a list")
    maps, _, _, _, _, _ = M.condition_maps(job, out, dict(p, region=chroms[0], region2=None), libraries=True)
    tables, panels = [], []
    for m in maps:
        clr = cooler.Cooler(m['uri'])
        m['cis_contacts'] = sum(M.cis_contacts(clr, chroms).values())
        pix = genome_pixels(clr, m['weight'], chroms)
        m['n_pixels'] = len(pix)
        tables.append(pix.assign(map=m['label'], condition=m['condition']))
        panels.append((f'{m["condition"]} ({m["label"]})', genome_dense(clr, pix, chroms) if p['figure'] else None))
    pixels = pd.concat(tables, ignore_index=True)[['map', 'condition', *M.COLUMNS]]
    pixels.to_csv(out / 'pixels.tsv', sep='\t', index=False, na_rep='NaN', float_format='%.17g')
    maps_t = M.maps_table(maps, {m['label']: {'n_pixels': m['n_pixels']} for m in maps})
    maps_t = maps_t.rename(columns={'cis_contacts_region_chroms': 'cis_contacts_chosen_chroms'})
    maps_t.to_csv(out / 'maps.tsv', sep='\t', index=False)
    files = {}
    binsize = int(cooler.Cooler(maps[0]['uri']).binsize)
    if p['figure']:
        import _mapplot as P
        P.draw(panels, out / 'region_map.png', f'genome, {len(chroms)} chromosomes ({binsize} bp, observed, '
               f'{p["normalization"]})', 'observed')
        files['figure'] = out / 'region_map.png'
    notes = [f'{m["label"]}: {m["how"]}; {m["cis_contacts"]:,} raw cis contacts on the {len(chroms)} chosen chromosomes'
             for m in maps]
    n_bins = len(cooler.Cooler(maps[0]['uri']).bins()[:].query('chrom in @chroms'))
    notes.append(f'region genome: {len(chroms)} chromosomes, {n_bins:,} bins of {binsize:,} bp, cis and trans pixels')
    facts = dict(region='genome', chroms=chroms, bin_size=binsize, normalization=p['normalization'], values='observed',
                 equal_depth=False, maps=[m['label'] for m in maps], n_bins=n_bins, seconds=timer.seconds())
    M.clean(job.get('tmp', out))
    write_result(job, tables={'pixels': out / 'pixels.tsv', 'maps': out / 'maps.tsv'}, files=files, facts=facts,
                 notes=notes)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    if p.get('shape') == 'triangle' and p.get('region2') not in (None, '', p.get('region')):
        raise ValueError('shape triangle draws one region against itself; a region pair (region2) is drawn square')
    if str(p.get('region')).lower() == 'genome':
        return genome(job, out, p, timer)
    if p['values'] not in ('observed', 'oe'):
        raise ValueError(f"values is observed or oe, got {p['values']!r} (a correlation map is contact_correlation_map)")
    maps, draws, chroms, sizes, first, second = M.condition_maps(job, out, p, libraries=True)
    tables, panels = [], []
    for m in maps:
        clr = cooler.Cooler(m['uri'])
        table = M.map_expected(clr, [first[0]], m['weight'], int(job.get('nproc', 1)))[0] if p['values'] == 'oe' else None
        pix = M.region_pixels(clr, m['weight'], p['values'], first, second, table)
        if pix.empty:
            raise ValueError(f'the map {m["label"]} has no contacts in {p["region"]} x {p.get("region2") or p["region"]}')
        m['n_pixels'] = len(pix)
        tables.append(pix.assign(map=m['label'], condition=m['condition']))
        panels.append((f'{m["condition"]} ({m["label"]})', pix))
    pixels = pd.concat(tables, ignore_index=True)[['map', 'condition', *M.COLUMNS]]
    pixels.to_csv(out / 'pixels.tsv', sep='\t', index=False, na_rep='NaN', float_format='%.17g')
    maps_t = M.maps_table(maps, {m['label']: {'n_pixels': m['n_pixels']} for m in maps})
    maps_t.to_csv(out / 'maps.tsv', sep='\t', index=False)
    tables_out = {'pixels': out / 'pixels.tsv', 'maps': out / 'maps.tsv'}
    if draws:
        pd.DataFrame(draws).to_csv(out / 'draws.tsv', sep='\t', index=False)
        tables_out['draws'] = out / 'draws.tsv'
    files = {}
    if p['figure']:
        import _mapplot as P
        binsize = cooler.Cooler(maps[0]['uri']).binsize
        dense = [(lab, P.to_dense(t, first, second, binsize, first == second)) for lab, t in panels]
        P.draw(dense, out / 'region_map.png', f'{p["region"]}' + (f' x {p["region2"]}' if p.get('region2') else '')
               + f' ({binsize} bp, {p["values"]}, {p["normalization"]})', p['values'], shape=p.get('shape') or 'square',
               start=first[1] // binsize * binsize, binsize=binsize)
        files['figure'] = out / 'region_map.png'
    notes = [f'{m["label"]}: {m["how"]}; {m["cis_contacts"]:,} raw cis contacts on {", ".join(chroms)}' for m in maps]
    if len(maps) > 1 and not p['equal_depth']:
        depths = [m['cis_contacts'] for m in maps]
        notes.append(f'maps at full depth (equal_depth off): cis contacts differ up to {max(depths) / max(min(depths), 1):.2f}-fold; '
                     'equal_depth=true draws them to the lowest')
    facts = dict(region=p['region'], region2=p.get('region2') or p['region'], bin_size=int(cooler.Cooler(maps[0]['uri']).binsize),
                 normalization=p['normalization'], values=p['values'], equal_depth=bool(p['equal_depth'] and len(maps) > 1),
                 maps=[m['label'] for m in maps], seconds=timer.seconds())
    M.clean(job.get('tmp', out))
    write_result(job, tables=tables_out, files=files, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

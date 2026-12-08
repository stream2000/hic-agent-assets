"""map_depth: how many contacts one sample's map holds, and the finest bin size it supports (Rao et al. 2014).

Inputs: map (a cooler URI; for an mcool every stored resolution of the file is searchable).
Params: min_contacts (1000), min_fraction (0.8), search_to_bp (stop the map-resolution search at this bin size; 0 =
every stored size).

Depth: total raw contacts (cooler info sum), cis raw contacts (upper-triangle pixels of each chromosome block, the main
diagonal included), trans = total - cis, all from the bound layer (the zoom layers of one mcool hold the same contacts).
The nuclear trans share counts stored pixels with both ends in all_nuclear; cis includes the main diagonal.

Map resolution (Rao et al. 2014, Cell 159:1665, Results "In situ Hi-C methodology and maps": "the smallest locus size
such that 80% of loci have at least 1,000 contacts"; Juicer misc/calculate_map_resolution.sh counts each read end in
its bin, cis and trans): for each stored bin size, coarse to fine, cooltools coverage on raw counts with no diagonal
dropped (each pixel counted at both of its bins, the main diagonal twice: the per-read-end count), the denominator every
bin of the chromosomes in the map except mitochondria. The search stops at the first size that fails or at
search_to_bp. The value is the smallest stored size that passes, an upper bound of the paper's number (the script steps
by 50 bp). The search may stop early (search_to_bp) and mitochondria are left out of the denominator.

Outputs: depth.tsv (one row), resolutions.tsv (one row per bin size examined), chroms.tsv (cis contacts per
chromosome)."""
import cooler
import numpy as np
import pandas as pd
from cooltools.api.coverage import coverage

from _hic import Timer, homolog_groups, raw_cis_trans, read_job, select_chroms, write_result
from _maps import cis_contacts, count_dtype

MITO = {'chrm', 'm', 'mt', 'chrmt'}


def layers(uri):
    """[(bin size, uri)] of the file behind `uri`: every /resolutions/N of an mcool, else the one cooler."""
    path = str(uri).split('::', 1)[0]
    groups = [g for g in cooler.fileops.list_coolers(path) if g.startswith('/resolutions/')]
    if not groups:
        return [(int(cooler.Cooler(str(uri)).binsize), str(uri))]
    return sorted(((int(g.rsplit('/', 1)[1]), f'{path}::{g}') for g in groups), reverse=True)


def search(levels, need, share, stop_bp, nproc):
    rows = []
    for size, uri in levels:
        if stop_bp and size < stop_bp:
            break
        clr = cooler.Cooler(uri)
        _, total = coverage(clr, ignore_diags=0, clr_weight_name=None, nproc=max(1, int(nproc)))
        chrom = clr.bins()[['chrom']][:].chrom.astype(str).str.lower().to_numpy()
        counts = np.asarray(total, dtype=float)[~np.isin(chrom, list(MITO))]
        enough = int(np.sum(counts >= need))
        fraction = enough / len(counts) if len(counts) else float('nan')
        rows.append(dict(bin_size=size, n_bins=int(len(counts)), n_bins_enough=enough, fraction_enough=fraction,
                         passes=bool(fraction >= share), median_contacts=float(np.median(counts)) if len(counts) else np.nan))
        if not rows[-1]['passes']:
            break
    return rows


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    uri = job['inputs']['map']
    clr = cooler.Cooler(uri)
    cast = float if count_dtype(clr).kind == 'f' else int
    total = cast(clr.info.get('sum') or clr.pixels()[:]['count'].sum())
    chroms = [str(c) for c in clr.chromnames]
    cis_by = cis_contacts(clr, chroms)
    cis = cast(sum(cis_by.values()))
    pd.DataFrame([{'chrom': c, 'cis_contacts': v} for c, v in cis_by.items()]).to_csv(out / 'chroms.tsv', sep='\t', index=False)
    need, share = float(p['min_contacts']), float(p['min_fraction'])
    stop = int(p.get('search_to_bp') or 0)
    levels = layers(uri)
    rows = search(levels, need, share, stop, job.get('nproc', 1)) if p.get('map_resolution', True) else []
    passing = [r['bin_size'] for r in rows if r['passes']]
    best = min(passing) if passing else None
    examined = [r['bin_size'] for r in rows]
    finer = [s for s, _ in levels if s < (min(examined) if examined else 0)]
    if not rows:
        how = 'not searched'
    elif best is None:
        how = (f'none of the examined sizes passes: the coarsest, {examined[0]} bp, has {rows[0]["fraction_enough"]:.1%} '
               f'of bins with >= {need:g} contacts')
    elif best == min(examined) and finer:
        how = (f'{best} bp passes; the search stopped there (search_to_bp {stop}), so finer stored sizes '
               f'({", ".join(map(str, sorted(finer, reverse=True)))}) were not examined')
    elif best == min(s for s, _ in levels) and len(levels) == 1:
        # one bin size in the file read (a .hic converted at the call's resolution, a single-resolution cooler): the
        # search had nothing finer to examine, whatever search_to_bp asked (a search to 10 kb read one 2.5 Mb layer only)
        how = (f'{best} bp passes, and it is the only bin size of the file read (a .hic sample is converted at the '
               f'call\'s resolution, one bin size per call): no finer size was examined; resolution=<a finer bin size> '
               'examines that size')
    elif best == min(s for s, _ in levels):
        how = f'{best} bp, the finest stored size, passes: the map may support finer bins than the file stores'
    else:
        how = f'{best} bp passes and the next finer stored size fails'
    for r in rows:
        r.update(min_contacts=need, min_fraction=share)
    pd.DataFrame(rows, columns=['bin_size', 'n_bins', 'n_bins_enough', 'fraction_enough', 'passes', 'median_contacts',
                                'min_contacts', 'min_fraction']).to_csv(out / 'resolutions.tsv', sep='\t', index=False,
                                                                        float_format='%.6g')
    row = {'total_contacts': total, 'cis_contacts': cis, 'trans_contacts': total - cis,
           'cis_share': cis / total if total else float('nan'), 'layer_bp': int(clr.binsize),
           'map_resolution_bp': best if best is not None else float('nan'),
           'fraction_enough_at_finest_examined': rows[-1]['fraction_enough'] if rows else float('nan'),
           'finest_examined_bp': min(examined) if examined else float('nan'), 'map_resolution_note': how}
    row['trans_share_nuclear'] = np.nan
    if clr.storage_mode == 'symmetric-upper':
        nuclear = select_chroms(clr, 'all_nuclear')
        groups = [members for members in homolog_groups(clr.chromnames).values() if len(members) > 1]
        if groups:
            all_cis, all_trans, homolog = raw_cis_trans(clr, clr.chromnames, separate_homologs=True)
            row['trans_contacts'] -= homolog
            row['homolog_contacts'] = homolog
            row['homolog_contigs'] = ' / '.join(' and '.join(members) for members in groups)
            if nuclear == clr.chromnames:
                nuclear_cis, nuclear_trans = all_cis, all_trans
            else:
                nuclear_cis, nuclear_trans, _ = raw_cis_trans(clr, nuclear, separate_homologs=True)
        else:
            nuclear_cis, nuclear_trans = raw_cis_trans(clr, nuclear)
        nuclear_total = nuclear_cis + nuclear_trans
        if nuclear_total > 0:
            row['trans_share_nuclear'] = format(nuclear_trans / nuclear_total, '.17g')
    pd.DataFrame([row]).to_csv(out / 'depth.tsv', sep='\t', index=False, float_format='%.6g')
    facts = {'definition': 'raw contacts of the bound layer (total = cooler info sum; cis = pixels of the chromosome '
                           'blocks); map resolution: Rao et al. 2014, >= min_contacts read ends in >= min_fraction of the '
                           'bins (mitochondria left out), searched over the stored bin sizes coarse to fine',
             'trans_share_nuclear_definition': 'T/(C+T) over stored values of the bound symmetric-upper layer, with '
                                               'both ends in all_nuclear and the main diagonal included in cis',
             'layers_stored': [s for s, _ in levels], 'seconds': timer.seconds()}
    notes = [f'map resolution: {how}'] if rows and len(levels) == 1 and best is not None else []
    write_result(job, tables={'depth': out / 'depth.tsv', 'resolutions': out / 'resolutions.tsv',
                              'chroms': out / 'chroms.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

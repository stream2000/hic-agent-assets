"""common_mask: the bins with no balancing weight in any map of the call, so that maps compared with each other are
read on the same pixels.

Inputs: maps [{label, path, group}]. Params: resolution, chroms, weight.

With weight NONE (a map stored already normalized, with no weight column) a bin is masked where its row has no finite
non-zero stored value: a measure reading such a map with weight NONE reads those bins as O/E 0, not as missing.

A bin with no weight (NaN: filtered by the balancing, blacklisted or unmappable) is masked in its map: every pixel in
its row and column is left out of what a measure reads there. Maps of one comparison mask different bins (depth,
mappability of the strain, the balancing's filters), so a change read on each map's own pixels also compares pixels
one map masks and another reads. The common mask is the union of the maps' masked bins: a measure given it reads, in
every map, only the pixels every map has. The maps must share one bin table (same assembly and bin size).

Outputs: masked_bins.tsv (chrom, start, end, n_maps_masked, maps_masked: the union, one row a bin) and summary.tsv (per
map: its own masked bins, the common ones, and the share of its read bins the common mask takes away)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, read_job, select_chroms, write_result


def masked(clr, chroms, weight):
    """The map's bin table on the chosen chromosomes with a boolean column masked: no finite weight, or with weight
    NONE (a map stored already normalized, with no weight column) no finite non-zero stored value in its row."""
    if weight:
        bins = clr.bins()[['chrom', 'start', 'end', weight]][:]
        bad = ~np.isfinite(bins[weight].to_numpy(float))
    else:
        bins = clr.bins()[['chrom', 'start', 'end']][:]
        bad = ~(empty_rows(clr) > 0)
    keep = bins.chrom.astype(str).isin(chroms).to_numpy()
    bins = bins[keep].reset_index(drop=True)
    return bins.assign(chrom=bins.chrom.astype(str), masked=bad[keep])[['chrom', 'start', 'end', 'masked']]


def empty_rows(clr, chunk=20_000_000):
    """Per bin, the number of pixels in its row and column with a finite non-zero stored value (both triangles)."""
    n = int(clr.info['nbins'])
    hits = np.zeros(n, np.int64)
    pix = clr.pixels()
    total = int(clr.info['nnz'])
    for lo in range(0, total, chunk):
        p = pix[lo:min(total, lo + chunk)]
        v = p['count'].to_numpy(float)
        ok = np.isfinite(v) & (v != 0)
        hits += np.bincount(p['bin1_id'].to_numpy()[ok], minlength=n)
        hits += np.bincount(p['bin2_id'].to_numpy()[ok], minlength=n)
    return hits


def basis(summary, n_bins, lack='no weight'):
    """The On these data sentence: what the common mask adds to each map."""
    parts = '; '.join(f'{r.sample} {r.masked_own_share:.1%} own, {r.added_share:.1%} more from the other maps'
                      for r in summary.itertuples())
    top = summary.sort_values('added_share', ascending=False).iloc[0]
    return (f'{int(summary.masked_common.iloc[0])} of {n_bins} bins have {lack} in at least one map: {parts}. The '
            f'mask takes most from {top["sample"]}: a change read on each map\'s own pixels there also compares bins only '
            'the other maps read. Give masked_bins.tsv as mask= to a measure that takes it, and read the change under '
            'both sets of pixels')


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    maps = job['inputs']['maps']
    if len(maps) < 2:
        raise ValueError('common_mask needs two or more maps: with one map the common mask is its own')
    clrs = {m['label']: cooler.Cooler(m['path']) for m in maps}
    group = {m['label']: m['group'] for m in maps}
    first = next(iter(clrs.values()))
    res = int(first.binsize)
    if p['resolution'] is not None and res != int(p['resolution']):
        raise ValueError(f'the maps have {res} bp bins, resolution {p["resolution"]} was asked')
    weight = None if str(p['weight']).upper() == 'NONE' else str(p['weight'])
    for label, clr in clrs.items():
        if int(clr.binsize) != res:
            raise ValueError(f'{label} has {clr.binsize} bp bins, the first map {res}: one bin table is needed')
        if weight and weight not in clr.bins().columns:
            raise ValueError(f'{label} has no weight column {weight!r}: the mask is read from the balancing weights; '
                             'for a map stored already normalized give weight=NONE (a bin with no contact is masked)')
    chroms = select_chroms(first, p['chroms'])
    tables = {label: masked(clr, chroms, weight) for label, clr in clrs.items()}
    ref = tables[next(iter(tables))][['chrom', 'start', 'end']]
    for label, t in tables.items():
        if not t[['chrom', 'start', 'end']].equals(ref):
            raise ValueError(f'{label} has another bin table on the chosen chromosomes (assembly or chromosome names '
                             'differ): no common mask')
    stack = np.column_stack([t.masked.to_numpy() for t in tables.values()])
    labels = list(tables)
    union = stack.any(axis=1)
    bins_out = ref[union].assign(n_maps_masked=stack[union].sum(axis=1),
                                 maps_masked=[','.join(l for l, m in zip(labels, row) if m) for row in stack[union]])
    n = len(ref)
    rows = []
    for k, label in enumerate(labels):
        own = int(stack[:, k].sum())
        read = n - own
        rows.append(dict(sample=label, condition=group[label], n_bins=n, masked_own=own, masked_common=int(union.sum()),
                         masked_own_share=own / n, masked_common_share=float(union.sum()) / n,
                         added_share=(int(union.sum()) - own) / read if read else np.nan))
    summary = pd.DataFrame(rows)
    paths = {}
    for name, frame in (('masked_bins', bins_out), ('summary', summary)):
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.10g')
        paths[name] = path
    write_result(job, tables=paths, facts=dict(bin_size=res, chroms=chroms, weight=weight or 'NONE', n_bins=n,
                                               n_masked=int(union.sum()), on_these_data=[basis(summary, n, 'no weight' if weight else 'no contact')],
                                               seconds=timer.seconds(),
                                               tool='cooler bin table (weights)' if weight else 'cooler pixels (rows with no contact)'))


if __name__ == '__main__':
    main()

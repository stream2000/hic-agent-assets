"""Single-sample fixed logarithmic distance bins with per-chromosome cis totals."""
import numpy as np
import pandas as pd
from ._common import one, read_table, write_table
from .overview_science import metrics


def label(bp):
    return f'{bp // 10**6}mb' if bp % 10**6 == 0 else f'{bp // 1000}kb' if bp % 1000 == 0 else f'{bp}bp'


def range_names(distances):
    """Distance ranges cut at the readout distances: below the first, between neighbours, above the last."""
    cuts = sorted(distances)
    edges = [0] + cuts + [np.inf]
    names = (['cis_share_below_' + label(cuts[0])]
             + [f'cis_share_{label(a)}_{label(b)}' for a, b in zip(cuts[:-1], cuts[1:])]
             + ['cis_share_above_' + label(cuts[-1])]) if cuts else []
    return list(zip(names, edges[:-1], edges[1:]))


def run(ctx, inputs, params):
    obj, exp = one(inputs, 'matrix'), one(inputs, 'expected')
    table, meta = read_table(exp.path)
    resolution = meta['bin_size']
    regions = pd.DataFrame(meta['view_regions'], columns=['chrom', 'start', 'end', 'name'])
    values = {d: [] for d in params['distances']}
    ranges = range_names(params['distances'])
    in_range, cis_all = {name: 0. for name, _, _ in ranges}, 0.
    details = []
    for chrom in params['chroms'] or regions.chrom.drop_duplicates().tolist():
        names = regions.loc[regions.chrom.eq(chrom), 'name']
        selected = table.loc[table.region1.isin(names) & table.region1.eq(table.region2)]
        total = float(selected['count.sum'].sum())
        bp = selected.dist.to_numpy() * resolution
        cis_all += total
        for name, lo, hi in ranges:
            in_range[name] += float(selected.loc[(bp >= lo) & (bp < hi), 'count.sum'].sum())
        for distance in values:
            index = int(np.floor(params['bins_per_decade'] * np.log10(distance)))
            lo, hi = 10**(index / params['bins_per_decade']), 10**((index + 1) / params['bins_per_decade'])
            part = selected.loc[(bp >= lo) & (bp < hi)]
            n = float(part.n_total.sum())
            value = float(np.divide(np.divide(float(part['count.sum'].sum()), total), n))
            values[distance].append(value)
            details.append(dict(chrom=chrom, distance=distance, low=lo, high=hi,
                                cis_total=total, n_total=n, probability=value))
    write_table(ctx, 'distance_bins.parquet', pd.DataFrame(details), tsv=True)
    names = {1000000: 'p_1mb', 10000000: 'p_10mb'}
    # Short- and long-range contact share (Lajoie 2015; Nakato 2023): raw cis counts in each distance range
    # over all cis counts of the analysed chromosomes, pooled across chromosomes.
    fractions = {name: in_range[name] / cis_all if cis_all else np.nan for name in in_range}
    return metrics(ctx, obj, {**{names.get(d, 'p_' + str(d)): float(np.mean(v)) for d, v in values.items()},
                              **fractions},
                   dict(source_matrix=obj.object_id, expected=exp.object_id, parameters=params,
                        normalization='raw chromosome cis count.sum / all-distance cis total / log-bin n_total; mean chromosomes',
                        range_fractions={name: [lo, None if hi == np.inf else hi] for name, lo, hi in ranges},
                        range_fraction_definition='raw cis count.sum with lo <= distance < hi over all-distance raw cis '
                                                  'count.sum (diagonals the expected table covers included), pooled over '
                                                  'the analysed chromosomes; not the QC cis_fraction (cis over all contacts). '
                                                  'Short/long-range contact shares are a common Hi-C summary (Lajoie 2015)'))

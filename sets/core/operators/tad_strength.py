"""Fixed reference domains measured with cooltools observed/expected snippets."""
import cooler
import numpy as np
import pandas as pd
from cooltools.api.snipping import ObsExpSnipper

from ._common import COORDS, one, read_table, write_table
from .overview_science import metrics, safe


def reference_domains(boundaries, view):
    rows = []
    for region in view.itertuples(index=False):
        positions = boundaries.loc[boundaries.chrom.eq(region.chrom)
            & boundaries.start.ge(region.start) & boundaries.start.lt(region.end), 'start']
        positions = positions.drop_duplicates().sort_values().tolist()
        rows.extend((region.chrom, start, end, region.name)
                    for start, end in zip(positions, positions[1:]))
    return pd.DataFrame(rows, columns=COORDS + ['region'])


def run(ctx, inputs, params):
    matrix, reference, expected = (one(inputs, slot) for slot in ('matrix', 'reference_set', 'expected'))
    table, settings = read_table(expected.path)
    view = pd.DataFrame(settings['view_regions'], columns=COORDS + ['name'])
    domains = reference_domains(read_table(reference.path)[0], view)
    snipper = ObsExpSnipper(cooler.Cooler(matrix.uri), table, view_df=view,
        cooler_opts={'balance': settings['weight_column']},
        min_diag=settings['ignore_diags'], expected_value_col='balanced.avg')
    values, counts = {}, {}
    for region, group in domains.groupby('region', sort=False):
        selected = snipper.select(region, region)
        for index, domain in group.iterrows():
            snippet = snipper.snip(selected, region, region,
                                   (domain.start, domain.end, domain.start, domain.end))
            valid = snippet[np.isfinite(snippet)]
            values[index] = float(valid.mean()) if len(valid) else np.nan
            counts[index] = len(valid)
    domains['oe_mean'] = pd.Series(values, dtype=float)
    domains['valid_pixels'] = pd.Series(counts, dtype='int64')
    domains['sample'] = matrix.facts['sample']
    definition = dict(reference_set=reference.object_id, expected=expected.object_id,
        bin_size=settings['bin_size'], view=settings['view'],
        weight=settings['weight_column'], ignore_diags=settings['ignore_diags'],
        expected_value_col='balanced.avg', smooth=settings['smoothed'],
        domains='adjacent reference boundary starts within each expected view region; no terminal domains',
        aggregation='mean of finite per-domain upper-triangle pixel O/E means; equal domain weight')
    write_table(ctx, 'tads.parquet', domains, safe(definition))
    return metrics(ctx, matrix, {'intra_domain_oe': float(domains.oe_mean.mean())},
                   dict(parameters=definition, n_tads=len(domains), n_valid_tads=int(domains.oe_mean.notna().sum())))

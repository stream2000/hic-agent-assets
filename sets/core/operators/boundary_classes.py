"""Measurement verb: each boundary of a fixed set, one sample against one sample, judged against the reference
replicates' own spread on the same scale (the per-loop classes of pair_classes, read on boundaries).

values: measure_boundaries tables (one per sample: chrom, start, end, is = log2 insulation, evaluable). Each sample
and position becomes one reading `insulation_depth` = -is (higher = stronger boundary, so weakened / strengthened
read as the boundary weakened / strengthened); a position not evaluable in a sample (the call_boundaries rule) is
NaN there, never 0, and pair_classes leaves it out for every pair. The classification is pair_classes' own code
(imported, not copied); this verb adds the window to the tables (window_bp column, one subdirectory per window and
depth seed) so several windows in one run do not overwrite each other.

consistent: pair_classes' table of the boundaries weakened / strengthened in every across pair of a condition (the
test boundaries of boundary_gene_fraction, same rule), with the window added like the other tables."""
from dataclasses import replace
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .pair_classes import run as pair_classes

COLUMNS = ['set_id', 'feature_id', 'sample', 'condition', 'replicate', 'region_id', 'common_support_id', 'metric',
           'value', 'n_valid', 'n_total']
METRIC = 'insulation_depth'


def readings(objs):
    frames = []
    for obj in objs:
        table = read_table(obj.path)[0].drop_duplicates(['chrom', 'start', 'end'])
        frames.append(pd.DataFrame({
            'set_id': None, 'sample': table['sample'], 'condition': table.condition,
            'replicate': table.replicate, 'region_id': table.chrom.astype(str),
            'feature_id': table.chrom.astype(str) + ':' + table.start.astype('int64').astype(str) + '-'
            + table.end.astype('int64').astype(str),
            'common_support_id': '', 'metric': METRIC,
            'value': np.where(table.evaluable.astype(bool), -pd.to_numeric(table['is']), np.nan),
            'n_valid': np.nan, 'n_total': np.nan}))
    return pd.concat(frames, ignore_index=True)[COLUMNS]



def run(ctx, inputs, params):
    window, seed = int(params['window']), params['depth_seed']
    work = ctx.staging / '_pair_classes'
    work.mkdir(parents=True, exist_ok=True)
    values = readings(inputs['values'])
    values.to_parquet(work / 'values.parquet', index=False)
    inner = pair_classes(replace(ctx, staging=work), {'values': [SimpleNamespace(path=work / 'values.parquet')]},
                         dict(reference_condition=params['reference_condition'], metric=METRIC, log2=False,
                              noise_quantile=params['noise_quantile'], depth_seed=None, result_key=''))
    where = f'result/boundary_classes/window{window}/' + (f'depth_seed{seed}/' if seed is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': seed}, window_bp=window)
    files, facts = {}, {}
    for name in ('pairs', 'reading', 'positions', 'consistent'):
        frame, meta = read_table(work / f'result/pair_classes/{name}.parquet')
        meta = dict(meta, window=window, readings='-log2 insulation at the fixed boundaries; NaN where not evaluable')
        files[name] = write_table(ctx, where + name + '.parquet', with_identity(frame, ident), meta, tsv=True)
        facts[name] = meta
    shutil.rmtree(work)
    return outputs(files, facts=facts, stats=dict(inner.stats, n_positions=int(values.feature_id.nunique())))

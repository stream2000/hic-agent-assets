"""Explicit adjacent-boundary domains, reusing the existing domain geometry."""
import numpy as np
import pandas as pd

from ._common import COORDS, chromsizes, one, output, read_table, write_table
from .tad_strength import reference_domains


def run(ctx, inputs, params):
    obj = one(inputs, 'boundaries')
    if params['method'] != 'adjacent_boundaries':
        raise ValueError('call_domains currently implements adjacent_boundaries, not Arrowhead or hicFindTADs')
    if inputs['expected']:
        _, settings = read_table(inputs['expected'][0].path)
        view = pd.DataFrame(settings['view_regions'], columns=COORDS + ['name'])
    else:
        view = pd.DataFrame([(c, 0, int(n), c) for c, n in chromsizes(ctx, obj).items()],
                            columns=COORDS + ['name'])
    if params['chroms']:
        view = view.loc[view.chrom.isin(params['chroms'])]
    frame = reference_domains(read_table(obj.path)[0], view)
    frame = frame.loc[(frame.end - frame.start).ge(params['min_length_bp'])].reset_index(drop=True)
    if params['max_length_bp'] is not None:
        frame = frame.loc[(frame.end - frame.start).le(params['max_length_bp'])].reset_index(drop=True)
    frame['set_id'], frame['feature_id'] = None, np.arange(len(frame)).astype(str)   # set: the record's
    frame['score'], frame['parent_id'], frame['level'] = np.nan, None, 0
    frame['method_id'] = params['method']
    frame = frame[['set_id', 'feature_id', 'chrom', 'start', 'end', 'score', 'parent_id', 'level', 'method_id', 'region']]
    # Variable-width intervals retain the source grid as provenance, not as
    # their own pixel binning (the engine checks actual coordinate widths).
    facts = {**{key: value for key, value in obj.facts.items() if key != 'binning'},
             'source_binning': obj.facts.get('binning'),
             'called_on': [obj.object_id], 'derivation': params,
             'domain_definition': 'adjacent unique boundary starts within view; no terminal domains',
             'view_regions': view.values.tolist()}
    return output('domains', write_table(ctx, 'domains.parquet', frame, facts), facts=facts,
                  stats={'n_domains': len(frame)})

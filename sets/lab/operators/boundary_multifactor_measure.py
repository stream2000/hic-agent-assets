"""CustardPy interval means, kept separate from cooltools boundary_values."""
import numpy as np
import pandas as pd
from ._common import COORDS, one, output, read_table, write_table
from .custard_insulation import METHOD
from ._sample_lineage import require_atomic_sample

def interval_means(track, boundaries):
    rows = []
    for chrom, start, end in boundaries[COORDS].itertuples(index=False, name=None):
        part = track.loc[track.chrom.eq(chrom) & track.start.ge(start) & track.start.lt(end)]
        rows.append((chrom, start, end, float(part.value.mean()) if len(part) and part.evaluable.all() else np.nan,
                     int(len(part)), bool(len(part) and part.evaluable.all())))
    return pd.DataFrame(rows, columns=COORDS+['value','n_bins','evaluable'])

def run(ctx, inputs, params):
    obj, ref = one(inputs, 'track'), one(inputs, 'boundaries')
    sample = obj.facts['sample']
    require_atomic_sample(obj.facts)
    if obj.facts.get('method') != METHOD:
        raise ValueError('CustardPy thresholds require CustardPy log1p insulation, not cooltools log2')
    frame = interval_means(read_table(obj.path)[0], read_table(ref.path)[0].drop_duplicates(COORDS))
    frame = frame.assign(sample=obj.facts['sample'], condition=obj.facts['condition'],
                         replicate=obj.facts.get('replicate'), window_bp=obj.facts['window'])
    facts = dict(obj.facts, reference_set=ref.object_id, geometry='mean of bins with start in [boundary.start,boundary.end)')
    where = 'result/boundary_multifactor_measure/' + obj.facts['sample'] + '/'
    (ctx.staging/where).mkdir(parents=True, exist_ok=True)
    return output('values', write_table(ctx, where+'values.parquet', frame, facts, tsv=True), facts=facts,
                  stats={'n_positions':len(frame),'n_evaluable':int(frame.evaluable.sum())})

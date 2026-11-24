"""CustardPy interval means, kept separate from cooltools boundary_values."""
import numpy as np
import pandas as pd
from . import _chromnames
from ._common import COORDS, one, output, read_table, write_table
from .custard_insulation import METHOD
from ._sample_lineage import require_atomic_sample

def interval_means(track, boundaries):
    # a track of a Juicer map spells 1 where the boundaries spell chr1 (or the reverse): read it in their spelling
    names = track.chrom.astype(str)
    track = track.assign(chrom=names.replace(_chromnames.rename(names.unique(), list(boundaries.chrom.astype(str).unique()))))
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
    if isinstance(obj.facts.get('window'), list):
        raise ValueError('the boundary classes read one insulation window (the 500 kb score of Nakato 2023); this track '
                         f"holds {obj.facts['window']}. Give window one value; the multi-scale tracks are scale_windows")
    frame = interval_means(read_table(obj.path)[0], read_table(ref.path)[0].drop_duplicates(COORDS))
    frame = frame.assign(sample=obj.facts['sample'], condition=obj.facts['condition'],
                         replicate=obj.facts.get('replicate'), window_bp=obj.facts['window'])
    facts = dict(obj.facts, reference_set=ref.object_id, geometry='mean of bins with start in [boundary.start,boundary.end)')
    where = 'result/boundary_multifactor_measure/' + obj.facts['sample'] + '/'
    (ctx.staging/where).mkdir(parents=True, exist_ok=True)
    return output('values', write_table(ctx, where+'values.parquet', frame, facts, tsv=True), facts=facts,
                  stats={'n_positions':len(frame),'n_evaluable':int(frame.evaluable.sum())})

"""Standard verb: each sample's log2 insulation at fixed positions.

One row per distinct position of the given set (exact chrom/start/end alignment, duplicates dropped, a
missing score stays NaN), with whether the position is evaluable in this sample: with support_fraction
the call_boundaries rule (finite, centre not bad, enough valid pixels, window inside the chromosome),
without it a finite score. Same reading as measure_features' boundary mode, one table instead of four.
Positions with a draw column (random_positions) are read draw by draw: one row per position and draw."""
import numpy as np
import pandas as pd

from ._common import COORDS, evaluable_bins, identity, one, outputs, read_table, with_identity, write_table

COLUMNS = ['sample', 'condition', 'replicate', 'chrom', 'start', 'end', 'is', 'evaluable']


def run(ctx, inputs, params):
    obj, positions = one(inputs, 'track'), one(inputs, 'boundaries')
    table = read_table(positions.path)[0]
    keys = COORDS + (['draw'] if 'draw' in table else [])
    intervals = table[keys].drop_duplicates().reset_index(drop=True)
    track = read_table(obj.path)[0]
    window = params['window']
    native = track.set_index(COORDS)[f'log2_insulation_score_{window}']
    where = pd.MultiIndex.from_frame(intervals[COORDS])
    measured = native.reindex(where).to_numpy()
    evaluable = (np.isfinite(measured) if params['support_fraction'] is None else pd.Series(
        evaluable_bins(ctx, obj, track, window, params['support_fraction']), index=native.index)
        .reindex(where).fillna(False).to_numpy(bool))
    frame = intervals.assign(sample=obj.facts['sample'], condition=obj.facts.get('condition'),
                             replicate=obj.facts.get('replicate'), **{'is': measured}, evaluable=evaluable)[COLUMNS + keys[3:]]
    facts = dict(sample=obj.facts['sample'], condition=obj.facts.get('condition'), positions=positions.object_id, track=obj.object_id, window=window,
                 eligible=('finite score' if params['support_fraction'] is None else
                           'call_boundaries evaluable rule at support_fraction'),
                 positions_derivation=positions.facts.get('derivation'))
    where = f"result/measure_boundaries/{obj.facts['sample']}/"
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'values.parquet', with_identity(frame, identity(params, window_bp=int(window))),
                       facts, tsv=True)
    return outputs({'values': path}, facts={'values': facts}, stats={'n_positions': len(frame)})

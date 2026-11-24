"""Selected-segment overlap/nearest relations to oriented reference PC1 transitions."""
import numpy as np
import pandas as pd
from ._common import COORDS, one, outputs, read_table, write_table
from .interval_relations import relation_pairs
from . import _chromnames

RELATION_COLUMNS = COORDS + ['condition', 'segment_id', 'relation', 'transition_position', 'left_label', 'right_label', 'overlap_bp', 'distance_bp']
def relations(segments, transitions, flank_bp):
    rows = []
    segments, transitions = segments.reset_index(drop=True), transitions.reset_index(drop=True)  # relation_pairs returns labels
    geometry = segments[COORDS].copy()
    geometry.start = (geometry.start-flank_bp).clip(lower=0)
    geometry.end += flank_bp
    for mode in ('overlap', 'nearest'):
        for i, j, overlap, distance in relation_pairs(geometry, transitions[COORDS], mode, 0, 1):
            segment = segments.iloc[i]
            transition = transitions.iloc[int(j)] if j is not None else None
            rows.append(dict(chrom=segment.chrom, start=segment.start, end=segment.end, condition=segment.condition,
                segment_id=segment.segment_id, relation=mode if j is not None else 'unmatched_'+mode,
                transition_position=transition.transition_position if transition is not None else np.nan,
                left_label=transition.left_label if transition is not None else '',
                right_label=transition.right_label if transition is not None else '', overlap_bp=overlap, distance_bp=distance))
    return pd.DataFrame(rows, columns=RELATION_COLUMNS)


def run(ctx, inputs, params):
    obj=one(inputs,'segments'); segments,meta=read_table(obj.path)
    transitions=read_table(one(inputs,'transitions').path)[0]
    # the transitions as the segments spell their chromosomes (a merged reference may spell 1 where the segments
    # spell chr1: _chromnames, one chromosome when the lengths agree)
    names=_chromnames.rename(list(transitions.chrom.astype(str).unique()),list(segments.chrom.astype(str).unique()))
    transitions=transitions.assign(chrom=transitions.chrom.astype(str).replace(names))
    if params['transition_flank_bp']<0:
        raise ValueError('transition_flank_bp must be nonnegative')
    frame=relations(segments,transitions,params['transition_flank_bp'])
    facts={**meta,**obj.facts,'reference_transitions':one(inputs,'transitions').object_id,
           'transition_flank_bp':params['transition_flank_bp'],'coordinate_system':'BED0 half-open; transitions use right PC1 bins',
           'chrom_spelling':'as the segments spell them'}
    dest='result/reference_drf_relations/'
    (ctx.staging/dest).mkdir(parents=True,exist_ok=True)
    path=write_table(ctx,dest+'relations.parquet',frame,facts,tsv=True)
    return outputs({'relations':path},facts={'relations':facts},stats={'n_relations':len(frame)})

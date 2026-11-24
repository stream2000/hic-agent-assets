"""Unique, bookended-merged first and last bins of TAD intervals (classify_boundaries.sh)."""
import bioframe
import numpy as np
import pandas as pd
from . import _chromnames
from ._common import COORDS, one, output, read_table, write_table

def endpoints(frame, bin_size):
    frame = frame[COORDS].drop_duplicates().copy()
    if (frame.end-frame.start < bin_size).any() or (frame.start < 0).any():
        raise ValueError('TAD intervals must be BED0 and at least one bin long')
    left = frame.assign(end=frame.start+bin_size)
    right = frame.assign(start=frame.end-bin_size)
    both = pd.concat([left, right], ignore_index=True).drop_duplicates()
    if both.empty:
        return both
    return bioframe.merge(both, min_dist=0)[COORDS]

def run(ctx, inputs, params):
    obj = one(inputs, 'tads')
    references = inputs['reference_matrix']
    members = [member for reference in references
               for member in (reference.facts.get('members') or [reference.facts['sample']])]
    if set(obj.facts.get('reference_members') or []) != set(members):
        raise ValueError('TAD reference_members must match the caller-pooled reference members')
    frame = read_table(obj.path)[0]
    if params['chroms']:
        # chroms comes in the reference matrix's spelling (the engine respells it per job); a TAD file may spell the
        # same chromosomes the other way (Juicer 1 vs UCSC chr1), so match by the chromosome, not the string
        asked = {_chromnames.key(c) for c in params['chroms']}
        frame = frame.loc[frame.chrom.astype(str).map(_chromnames.key).isin(asked)]
    boundaries = endpoints(frame, params['bin_size']).assign(strength=np.nan, evaluable=True)
    # Merged endpoints have variable width; source grid is provenance, not output binning.
    facts = {k: v for k, v in obj.facts.items() if k != 'binning'}
    facts['reference'] = references[0].facts['reference']
    facts.update(reference_members=members, source_binning={'bin_size': params['bin_size']}, derivation=dict(
        method='TAD first/last bin union; bookended merge', source_set=obj.object_id,
        bin_size=params['bin_size'], external=False))
    return output('boundaries', write_table(ctx, 'endpoints.parquet', boundaries, facts), facts=facts,
                  stats={'n_tads': len(frame), 'n_boundaries': len(boundaries)})

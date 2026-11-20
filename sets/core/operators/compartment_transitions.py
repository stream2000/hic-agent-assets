"""Standard verb: the A/B transitions along one PC1 track (compartment_compare's transitions operation).

Touching finite bins of opposite sign on one chromosome, zero counted as A, the right bin as the interval
(pc1_transitions, unchanged); missing or non-finite bins are not bridged."""
import hashlib
from dataclasses import replace
from pathlib import Path

from . import pc1_transitions
from ._common import one, read_table, write_table


def run(ctx, inputs, params):
    track = one(inputs, 'track')
    frame = read_table(track.path)[0]
    if params['chroms']:
        frame = frame.loc[frame.chrom.isin(params['chroms'])]
    source = replace(track, path=write_table(ctx, 'track.parquet', frame))
    result = pc1_transitions.run(ctx, {'track': [source]}, {'value_column': params['value_column']})
    # a track of no sample is named by the hash of its file, never by its object id (the files hold content only)
    key = params['result_key'] or (hashlib.sha256(Path(track.path).read_bytes()).hexdigest()[:12]
                                   if track.facts.get('sample') is None else track.facts['sample'])
    dest = replace(ctx, staging=ctx.staging / 'result/compartment_transitions' / key)
    dest.staging.mkdir(parents=True, exist_ok=True)
    result.files['transitions'] = write_table(dest, 'transitions.parquet',
        read_table(result.files['transitions'])[0], result.facts['transitions'], tsv=True)
    return result

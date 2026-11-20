"""Pair a reference loop set with called loop sets (or a matrix's registered loops) by both anchors (interval_relations' loop match), with
the retained / lost / new loops, retention by length class, and the per-set counts (feature_summary's
relation counts)."""
from types import SimpleNamespace

from . import feature_summary, interval_relations
from ._common import read_table, write_table
from ._custardpy import registered_feature
from ._relocate import drop, relocate
from .loop_detector import detector_of, joined

# interval_relations parameters a loop match does not read (flank_bp: loop pairing never expands).
FIXED = dict(operation='match', flank_bp=0, min_overlap_bp=1, window=None)
SUMMARY = dict(feature_kinds=[], group_by=[], bins_per_decade=10, window=None, chroms=[])


def run(ctx, inputs, params):
    # A depth draw: its own subdirectory and the branch / depth_seed columns. Without a seed the parameters
    # reaching interval_relations are the ones it always had (no branch column).
    params = dict(params)
    seed = params.pop('depth_seed', None)
    if seed is not None:
        params.update(depth_seed=seed, result_key=f"{params['result_key'] or 'match'}/depth_seed{seed}")
    # The tolerance is tolerance_bp when given, else match_tolerance_bins x bin_size (interval_relations' rule).
    tolerance = (dict(match_tolerance_bins=None) if params['tolerance_bp'] is not None else dict(tolerance_bp=0))
    query = {'right_loops': [o for o in inputs['query'] if o.type == 'loop_set'],
             'right_registered_loops': [o for o in inputs['query'] if o.type == 'matrix']}
    result = interval_relations.run(ctx, {'left_loops': inputs['reference'], **query},
                                    dict(params, **FIXED, **tolerance))
    files, facts = result.files, result.facts
    # The same counts feature_summary gives for a match relations table, read from this step's table.
    relations = SimpleNamespace(object_id='relations', path=files['relations'], facts=facts['relations'])
    counts = feature_summary.run(ctx, {slot: [] for slot in ('matrices', 'boundaries', 'loops', 'domains', 'tads', 'peaks')}
                                 | {'relations': [relations]}, dict(SUMMARY, label=params['result_key']))
    where = files['relations'].parent
    summary = where / 'summary.parquet'
    for suffix in ('.parquet', '.tsv'):
        counts.files['summary'].with_suffix(suffix).rename(summary.with_suffix(suffix))
    drop(ctx, ctx.staging / 'result' / 'feature_summary', files['intervals'],
         *(files[name] for name in ('retained', 'lost', 'new', 'matches')))
    result.files = {'relations': files['relations'], 'retained': files['retained_loops'], 'lost': files['lost_loops'],
                    'new': files['new_loops'], 'length_classes': files['length_classes'], 'summary': summary}
    result.facts = {'relations': facts['relations'], 'retained': facts['retained_loops'], 'lost': facts['lost_loops'],
                    'new': facts['new_loops'], 'length_classes': facts['length_classes'],
                    'summary': counts.facts['summary']}
    relocate(ctx, result, 'interval_relations', 'match_loops')
    # Both sides' detectors on every length-class row (from the sets' own facts): a card says when they differ.
    reference = joined(detector_of(o.facts) for o in inputs['reference'])
    by_sample = {o.facts.get('sample'): (detector_of(o.facts) if o.type == 'loop_set' else
                                         ((registered_feature(o, 'loop') or {}).get('algorithm') or 'registered loop calls'))
                 for o in inputs['query']}
    path = result.files['length_classes']
    frame, meta = read_table(path)
    frame['reference_detector'] = reference
    frame['query_detector'] = frame['sample'].map(by_sample).fillna(joined(by_sample.values()) if by_sample else '')
    write_table(ctx, str(path.relative_to(ctx.staging)), frame, meta, tsv=True)
    # Those lists name interval_relations parameters (tolerance_bp, min_overlap_bp) this action does not have.
    result.stats = {k: v for k, v in result.stats.items() if k not in ('unused_params', 'effective_params')}
    return result

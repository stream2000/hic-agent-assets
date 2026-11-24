"""Boundaries called on each condition's own pooled map: the domains of every condition by the family's recipe.

The control-based route calls boundaries once, on the pooled control map (pooled-reference, insulation,
call_boundaries), and every sample is measured on those fixed domains. Bonev et al. 2017 (Cell 171:557, Fig. 3A and
S4A) average each stage over its own TADs instead. This operator gives that set: per condition, the replicates' raw
counts added and the sum rebalanced on the same contacts and settings as the replicates (merge_replicates with
rebalance false, then rebalance_matrix with like bound, inherit_contacts true, max_iters 2000: the pooled-reference
steps), a condition with one sample being its own map; on that map cooltools insulation at every window (insulation)
and the boundaries called at each window (call_boundaries, the family's threshold and support_fraction). The control
condition's map is the pooled control map the family already made (`pooled`), not merged again, so its rows are the
control-based set's boundaries. Use its insulation track if the calling fragment already computed it.

One boundary set: the call_boundaries columns plus condition and window_bp, every condition and window in one table
(one step for all windows, shared by the window blocks). A sample's measurement reads the rows of its own condition
and window (_condition_rows.own_rows, in measure_domains and domain_pileup). The merged maps and tracks are made under
the step's scratch area and deleted with it."""
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from hicagent.asset_api import StepInput

from . import call_boundaries, insulation, merge_replicates, rebalance_matrix
from ._common import COORDS, output, read_table, sorted_table, write_table

HERE = Path(__file__).resolve().parent
COLUMNS = COORDS + ['strength', 'evaluable', 'condition', 'window_bp']


def _defaults(file, name):
    """The registered defaults of another operator (the values the pooled-reference steps use when they set none)."""
    spec = yaml.safe_load((HERE / file).read_text())['operators'][name]['params']
    return {k: v['default'] for k, v in spec.items() if 'default' in v}


def _pooled(ctx, members, condition, pooled, chroms):
    """(map, how): the one sample, the given pooled map when it merged exactly these replicates, or the replicates'
    raw counts merged and rebalanced like them (the pooled-reference steps)."""
    if len(members) == 1:
        return members[0], 'the sample itself'
    names = sorted(m.facts['sample'] for m in members)
    if pooled is not None and sorted(pooled.facts.get('members') or []) == names:
        return pooled, f'pooled from {len(members)} replicates (the pooled control map of the family)'
    work = replace(ctx, staging=Path(ctx.tmp) / f'merge-{condition}', tmp=Path(ctx.tmp) / f'merge-{condition}-tmp')
    work.tmp.mkdir(parents=True, exist_ok=True)
    raw = merge_replicates.run(work, {'matrices': members},
                               dict(_defaults('overview.yaml', 'merge_replicates'), sample=f'pooled_{condition}',
                                    condition=condition))
    raw_obj = StepInput(f'merged:{condition}', 'matrix', raw.files['matrix'], None, raw.facts['matrix'])
    work = replace(work, staging=Path(ctx.tmp) / f'balance-{condition}')
    balanced = rebalance_matrix.run(work, {'matrix': [raw_obj], 'like': members},
                                    dict(_defaults('rebalance_matrix.yaml', 'rebalance_matrix'),
                                         chroms=chroms, inherit_contacts=True, max_iters=2000))
    facts = dict(balanced.facts['matrix'])
    facts.setdefault('reference', members[0].facts.get('reference'))
    return (StepInput(f'pooled:{condition}', 'matrix', balanced.files['matrix'], None, facts),
            f'pooled from {len(members)} replicates, rebalanced like them')


def run(ctx, inputs, params):
    matrices, pooled = inputs['matrices'], (inputs.get('pooled') or [None])[0]
    pooled_track = (inputs.get('pooled_track') or [None])[0]
    windows = params['windows'] if isinstance(params['windows'], list) else [params['windows']]
    windows = sorted({int(w) for w in windows})
    if not windows:
        raise ValueError('condition_boundaries needs at least one insulation window')
    groups = {}
    for obj in matrices:
        groups.setdefault(obj.facts['condition'], []).append(obj)
    reference = params.get('reference_condition')
    if reference is not None and reference not in groups:
        raise ValueError(f'the control condition {reference!r} has no matrix among the inputs '
                         f'(conditions: {", ".join(map(str, groups))})')
    frames, made = [], []
    for condition, members in groups.items():
        cmap, how = _pooled(ctx, members, condition, pooled, params['chroms'])
        if pooled_track is not None and pooled is not None and cmap.object_id == pooled.object_id:
            track_obj = pooled_track
        else:
            work = replace(ctx, staging=Path(ctx.tmp) / f'insulation-{condition}')
            track = insulation.run(work, {'matrix': [cmap]}, dict(
                _defaults('overview.yaml', 'insulation'), window=windows, chroms=params['chroms']))
            track_obj = StepInput(f'track:{condition}', 'insulation_track', track.files['track'], None,
                                  dict(track.facts['track'], sample=cmap.facts.get('sample'), condition=condition,
                                       reference=cmap.facts.get('reference')))
        for window in windows:
            work = replace(ctx, staging=Path(ctx.tmp) / f'calls-{condition}-{window}')
            calls = call_boundaries.run(work, {'track': [track_obj], 'cutoff': []},
                                        dict(window=window, threshold=params['threshold'],
                                             support_fraction=params.get('support_fraction')))
            frame = read_table(calls.files['boundaries'])[0]
            frames.append(frame.assign(condition=condition, window_bp=window))
            made.append(dict(condition=condition, window_bp=window, members=sorted(m.facts['sample'] for m in members),
                             map=how, cutoff=calls.stats['cutoff'], n_boundaries=calls.stats['n_boundaries']))
    table = sorted_table(pd.concat(frames, ignore_index=True)[COLUMNS])
    facts = {'per_condition': True, 'conditions': list(groups), 'windows': windows,
             'called_on': made,
             'derivation': {'method': 'cooltools.insulation', 'detector': (
                 f"cooltools 0.7.0 insulation on each condition's pooled map, {params['threshold']} threshold, called here"
                 + (f", evaluable at support_fraction {params['support_fraction']}"
                    if params.get('support_fraction') is not None else '')),
                 'threshold': params['threshold'], 'support_fraction': params.get('support_fraction'),
                 'external': False}}
    reference = inputs['matrices'][0].facts.get('reference')
    if reference is not None:
        facts['reference'] = reference
    path = write_table(ctx, 'boundaries.parquet', table, facts)
    where = 'result/condition_boundaries/'
    (ctx.staging / where).mkdir(parents=True)
    write_table(ctx, where + 'conditions.parquet', pd.DataFrame(made).assign(
        members=lambda f: f.members.map(','.join)), facts, tsv=True)
    return output('boundaries', path, facts=facts,
                  stats={'n_boundaries': {f"{m['condition']}@{m['window_bp']}": m['n_boundaries'] for m in made}})

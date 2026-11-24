"""Loops on each condition's merged map: the replicates of one condition merged first, then loops called on that one
map, and the strength at the fixed positions read on it (descriptive, beside the per-sample readings).

Usual practice calls loops on the replicates combined (Rao 2014 calls HiCCUPS on the combined maps; the old library
merges the control replicates before calling, pooled-reference). Per condition: two or more replicates have their raw
counts added and the sum rebalanced on the analysis chromosomes as the replicates' weight column records
(raw merge, then rebalance_matrix with like bound, max_iters 2000, as for the pooled control map).
A condition with one sample is its own map. On it: the distance expected (expected,
as loop-calls), cooltools dots (call_loops with its defaults), and the centre O/E, the loop over its HiCCUPS donut and
the Juicer APA P2LL at the fixed positions (loop_pileup, as loop-strength, no shifted controls). One merged map per
condition has no replicate to compare with, so nothing here is judged; a merged map is not a biological replicate, and
its depth is the sum of its replicates' (a condition with more replicates calls more loops on it).

Equal depth is part of what the count is (registry loop_count_change equal_depth_definition): how many loops a caller
finds grows with map depth (Rao 2014; Forcato 2017), and a merged map's depth is the sum of its replicates', so a
condition merged from three replicates beside one with a single sample calls more loops for its depth alone. With two
or more conditions' maps, each map is also drawn per chromosome (cis) to the lowest cis contacts among the maps on that
chromosome (downsample_matrix, scope chromosome_cis, seed DEPTH_SEED: one draw), rebalanced like the map it came from
(rebalance_matrix, cis per chromosome as a cis draw is, max_iters 2000), and loops called and counted on it again
(branch=depth, depth_seed DEPTH_SEED; the full-depth rows are branch=main). The shallowest map is drawn too (it keeps its
contacts), so every map of the equal-depth branch is drawn and balanced alike. The strength at the fixed positions is
read at full depth only.

The merged maps are made under the step's staging area and deleted once read; only the tables are kept. The control map
the fixed positions were called on (pooled-reference, given as `pooled`) is used for the condition whose replicates it
merged instead of merging them again. Compatible expected tables, raw calls and balanced draws already requested in
the graph are read as optional candidates; different inputs, caller parameters, seeds, quotas or balance settings
are computed normally. Conditions run concurrently inside the request's assigned core budget."""
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import yaml

from hicagent.asset_api import StepInput

from . import call_loops, downsample_matrix, expected, loop_pileup, merge_replicates, rebalance_matrix
from ._common import one_spelling, outputs, read_table, write_table
from .loop_detector import source_of
from ._limits import DataUnavailable
from .overview_science import BEDPE

HERE = Path(__file__).resolve().parent
STRENGTH = ('center_oe', 'center_over_donut', 'apa_p2ll')
SUMMARY = ['branch', 'depth_seed', 'sample', 'condition', 'n_replicates', 'members', 'map', 'cis_contacts', 'metric',
           'value', 'n_eligible', 'not_evaluable', 'loop_source']
COUNTS = ('loop_count', 'loop_length_median_bp')
# the one draw the equal-depth count is defined on (registry equal_depth_definition seeds: 1)
DEPTH_SEED = 0


def _defaults(file, name):
    """The registered defaults of another operator (the same values its own steps use)."""
    spec = yaml.safe_load((HERE / file).read_text())['operators'][name]['params']
    return {k: v['default'] for k, v in spec.items() if 'default' in v}


def equal_depth_params(chroms, target, seed, weight=None):
    """(draw, rebalance) params of the equal-depth map: each chromosome drawn to its target cis contacts, then rebalanced
    cis like the map it came from (max_iters 2000). Shared by every operator that counts at equal depth; weight names the
    column the rebalance writes when the source's own is not the default."""
    draw = dict(_defaults('downsample_matrix.yaml', 'downsample_matrix'), scope='chromosome_cis', seed=seed,
                target_contacts=target, chroms=chroms)
    balance = dict(_defaults('rebalance_matrix.yaml', 'rebalance_matrix'), cis_only=True, max_iters=2000, chroms=chroms)
    if weight is not None:
        balance['weight'] = weight
    return draw, balance


def _merged(ctx, members, condition, chroms, pooled=None):
    """The condition's map: the one matrix, the pooled map already made from exactly these replicates (the control map
    the fixed positions were called on), or its replicates' raw counts merged and rebalanced like them."""
    if len(members) == 1:
        return members[0], 'the sample itself'
    names = sorted(m.facts['sample'] for m in members)
    if pooled is not None and sorted(pooled.facts.get('members') or []) == names:
        return pooled, f"merged from {len(members)} replicates (the pooled map the fixed positions were called on)"
    params = dict(_defaults('overview.yaml', 'merge_replicates'), sample=f'merged_{condition}', condition=condition)
    raw = merge_replicates.run(ctx, {'matrices': members}, params)
    raw_obj = StepInput(f'raw:{condition}', 'matrix', raw.files['matrix'], None, raw.facts['matrix'])
    balance = dict(_defaults('rebalance_matrix.yaml', 'rebalance_matrix'), chroms=chroms,
                   inherit_contacts=True, max_iters=2000)
    result = rebalance_matrix.run(replace(ctx, staging=ctx.staging / 'balance'),
                                  {'matrix': [raw_obj], 'like': members}, balance)
    facts = result.facts['matrix']
    return StepInput(f'merged:{condition}', 'matrix', result.files['matrix'], None, facts), \
        f"merged from {len(members)} replicates, rebalanced like them"


def _cis(obj, chroms):
    """{chrom: raw cis contacts} of a map on the chromosomes analysed."""
    clr = cooler.Cooler(obj.uri)
    return {c: int(downsample_matrix._cis_pixels(clr, c)['count'].sum()) for c in chroms or clr.chromnames}


def _reuse(candidates, operator, params, inputs, ignored=()):
    """Same producing operation and inputs; result_key/depth_seed only label a caller's summary, not its loops."""
    settings = {k: v for k, v in params.items() if k not in ignored}
    for obj in candidates:
        made = obj.facts.get('computation', {})
        if (made.get('current') and made.get('operator') == operator and made.get('inputs') == inputs
                and {k: v for k, v in made.get('params', {}).items() if k not in ignored} == settings):
            return obj
    return None


def _saved(reuse, name):
    reuse['counts'][name] = reuse['counts'].get(name, 0) + 1


def _depth_matrix(reuse, obj, target, draw_params, bal_params):
    """An existing balanced draw of this exact source, seed, cis quotas and balancing settings."""
    for candidate in reuse.get('reuse_matrices', []):
        sampling = candidate.facts.get('sampling', {})
        made = candidate.facts.get('computation', {})
        if (made.get('current') and made.get('operator') == 'rebalance_matrix' and made.get('params') == bal_params
                and made.get('inputs', {}).get('like') == [obj.object_id]
                and sampling.get('source_matrix') == obj.object_id
                and sampling.get('scope') == draw_params['scope']
                and sampling.get('seed') == draw_params['seed']
                and sampling.get('chunksize') == draw_params['chunksize']
                and {c: n['target'] for c, n in sampling.get('counts', {}).items()} == target):
            _saved(reuse, 'downsample_matrix'); _saved(reuse, 'rebalance_matrix')
            return candidate, float(sum(n['realized'] for n in sampling['counts'].values()))
    return None, None


def _count(work, obj, exp_params, call_params, base, condition, n, reuse):
    """(rows of loop_count and loop_length_median_bp, the calls or None, the expected) of loops cooltools dots calls on
    one map; base takes the loop source (detector and bin size) of the calls."""
    # On whole chromosomes the arm filter cannot affect a cached expected table.
    ignored = ('exclude_all_n_arms',) if exp_params['view'] == 'chrom' else ()
    exp_obj = _reuse(reuse.get('reuse_expecteds', []), 'expected', exp_params, {'matrix': [obj.object_id]}, ignored)
    if exp_obj is not None:
        _saved(reuse, 'expected')
    else:
        e = expected.run(replace(work, staging=work.staging / 'expected'), {'matrix': [obj]}, exp_params)
        exp_obj = StepInput(f'expected:{condition}', 'expected_table', e.files['expected'], None, e.facts['expected'])
    cached = _reuse(reuse.get('reuse_calls', []), 'call_loops', call_params,
                    {'matrix': [obj.object_id], 'expected': [exp_obj.object_id]}, ('depth_seed', 'result_key'))
    if cached is not None:
        _saved(reuse, 'call_loops')
        loops, facts = read_table(cached.path)[0], cached.facts
    else:
        try:
            c = call_loops.run(replace(work, staging=work.staging / 'calls'), {'matrix': [obj], 'expected': [exp_obj]},
                               call_params)
        except ValueError as exc:   # cooltools dots refuses the map (e.g. a bin size too coarse for its kernels)
            return [dict(base, metric=m, value=np.nan, n_eligible=np.nan, not_evaluable=f'calling failed: {exc}')
                    for m in COUNTS], None, exp_obj
        loops, facts = read_table(c.files['loops'])[0], c.facts['loops']
    base['loop_source'] = source_of(facts)   # the detector and bin size this count is a count of
    span = (loops.start2 + loops.end2 - loops.start1 - loops.end1) / 2
    return [dict(base, metric='loop_count', value=float(len(loops)), n_eligible=np.nan, not_evaluable=''),
            dict(base, metric='loop_length_median_bp', value=float(span.median()) if len(loops) else np.nan,
                 n_eligible=np.nan, not_evaluable='' if len(loops) else 'no loop called')], \
        loops.assign(condition=condition, n_replicates=n), exp_obj


def _main(task):
    ctx, k, condition, members, pooled, positions, params, exp_params, call_params, ml_params, candidates = task
    reuse = dict(candidates, counts={})
    rows, calls = [], []
    work = replace(ctx, staging=ctx.staging / '_work' / str(k))
    names = ', '.join(m.facts['sample'] for m in members)
    # one map per condition: its sample is the merged map (or the condition's one sample), so the pair table and
    # the replicate rule read it as any per-sample value (no replicate pair: no_replicates, weak evidence)
    sample = members[0].facts['sample'] if len(members) == 1 else f'merged_{condition}'
    base = dict(branch='main', depth_seed=np.nan, sample=sample, condition=condition, n_replicates=len(members),
                members=names, cis_contacts=np.nan)
    try:
        obj, how = _merged(work, members, condition, params['chroms'], pooled)
    except (ValueError, DataUnavailable) as exc:   # the merged map did not balance: said, the other conditions go on
        rows += [dict(base, map='not made', metric=m, value=np.nan, n_eligible=np.nan, not_evaluable=str(exc))
                 for m in (*COUNTS, *STRENGTH)]
        return rows, calls, None, reuse['counts']
    cis = _cis(obj, params['chroms'])
    base.update(map=how, cis_contacts=float(sum(cis.values())))
    got, loops, exp_obj = _count(work, obj, exp_params, call_params, base, condition, len(members), reuse)
    rows += got
    if loops is not None:
        calls.append(loops)
    m = loop_pileup.run(replace(work, staging=work.staging / 'strength'),
                          {'matrices': [obj], 'expecteds': [exp_obj], 'loops': [positions]}, ml_params)
    summary = read_table(m.files['summary'])[0]
    for metric in STRENGTH:
        got = summary.loc[summary.metric.eq(metric)]
        if got.empty:
            continue
        r = got.iloc[0]
        rows.append(dict(base, metric=metric, value=float(r['value']), n_eligible=r.get('n_eligible', np.nan),
                         not_evaluable=r.get('not_evaluable') or ''))
    return rows, calls, (work, obj, cis, base, condition, len(members)), reuse['counts']


def _depth(task):
    (work, obj, cis, base, condition, n), target, draw_params, bal_params, exp_params, call_params, candidates = task
    reuse = dict(candidates, counts={})
    rows = []
    base = dict(base, branch='depth', depth_seed=DEPTH_SEED, cis_contacts=float(sum(target.values())))
    here = replace(work, staging=work.staging / 'depth')
    balanced, realized = _depth_matrix(reuse, obj, target, draw_params, bal_params)
    if balanced is None:
        try:
            d = downsample_matrix.run(replace(here, staging=here.staging / 'draw'),
                                      {'matrix': [obj], 'reference': []}, draw_params)
            drawn = StepInput(f'drawn:{condition}', 'matrix', d.files['matrix'], None, d.facts['matrix'])
            b = rebalance_matrix.run(replace(here, staging=here.staging / 'balance'),
                                     {'matrix': [drawn], 'like': [obj]}, bal_params)
        except (ValueError, DataUnavailable) as exc:   # the draw did not balance: no equal-depth count, said
            rows += [dict(base, metric=m, value=np.nan, n_eligible=np.nan, not_evaluable=f'equal depth: {exc}')
                     for m in COUNTS]
            return rows, reuse['counts']
        base['cis_contacts'] = float(read_table(d.files['draws'])[0].realized_contacts.sum())
        balanced = StepInput(f'equal:{condition}', 'matrix', b.files['matrix'], None, b.facts['matrix'])
    else:
        base['cis_contacts'] = realized
    got, loops, _ = _count(here, balanced, exp_params, call_params,
                           dict(base, map=base['map'] + '; drawn to the lowest cis contacts per chromosome'),
                           condition, n, reuse)
    rows += got
    return rows, reuse['counts']


def _parallel(function, tasks, nproc):
    """Condition jobs own separate staging trees and random streams; keep their input order in the tables.

    Split the assigned cores between workers, so nested cooler/cooltools pools stay inside this job's allocation.
    """
    if nproc == 1 or len(tasks) <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=min(nproc, len(tasks)),
                             mp_context=multiprocessing.get_context('fork')) as pool:
        return list(pool.map(function, tasks))


def run(ctx, inputs, params):
    one_spelling(inputs['matrices'], 'condition_merged_loops', 'the merged maps of all conditions share one chromosome '
                 'list, one loop position table and one per-chromosome equal-depth target')
    positions = inputs['positions'][0]
    pooled = (inputs.get('pooled') or [None])[0]
    by_condition = {}
    for obj in inputs['matrices']:
        by_condition.setdefault(obj.facts['condition'], []).append(obj)
    exp_params = dict(_defaults('expected.yaml', 'expected'), view=params['view'], chroms=params['chroms'],
                      exclude_all_n_arms=False)
    call_params = dict(_defaults('recovery_loops.yaml', 'call_loops'), view=params['view'], chroms=params['chroms'],
                       lambda_bin_fdr=params['lambda_bin_fdr'])
    ml_params = dict(_defaults('loop_pileup.yaml', 'loop_pileup'), view=params['view'], chroms=params['chroms'],
                     flank=params['flank'], center_window=params['center_window'], min_distance=params['min_distance'],
                     max_distance=params['max_distance'], common_support='center', shift_controls=0,
                     backgrounds=['donut', 'p2ll'], result_key='primary')
    # Every main map must be made before finding the common cis target; all depth counts use that target.
    workers = min(ctx.nproc, len(by_condition))
    work_ctx = replace(ctx, nproc=max(1, ctx.nproc // workers))
    candidates = {name: list({obj.object_id: obj for obj in inputs.get(name, [])}.values())
                  for name in ('reuse_expecteds', 'reuse_calls', 'reuse_matrices')}
    saved = {}
    def tally(counts):
        for name, n in counts.items():
            saved[name] = saved.get(name, 0) + n
    tasks = [(work_ctx, k, condition, members, pooled, positions, params, exp_params, call_params, ml_params, candidates)
             for k, (condition, members) in enumerate(by_condition.items())]
    rows, calls, made = [], [], []
    for got, loops, item, reused in _parallel(_main, tasks, ctx.nproc):
        tally(reused)
        rows += got
        calls += loops
        if item is not None:
            made.append(item)
    if len(made) > 1:
        # equal depth, as the count is defined: every map drawn per chromosome to the lowest cis contacts among the
        # maps there, rebalanced like the map it came from, and called again
        target = {c: min(cis[c] for _, _, cis, *_ in made) for c in made[0][2]}
        draw_params, bal_params = equal_depth_params(params['chroms'], target, DEPTH_SEED)
        tasks = [(item, target, draw_params, bal_params, exp_params, call_params, candidates) for item in made]
        for got, reused in _parallel(_depth, tasks, ctx.nproc):
            tally(reused)
            rows += got
    for work, *_ in made:
        shutil.rmtree(work.staging, ignore_errors=True)   # the merged maps, the draws and the intermediates
    shutil.rmtree(ctx.staging / '_work', ignore_errors=True)
    summary = pd.DataFrame(rows, columns=SUMMARY)
    loops = (pd.concat(calls, ignore_index=True) if calls else pd.DataFrame(columns=[*BEDPE, 'feature_id']))
    loops = loops.reindex(columns=['condition', 'n_replicates', *BEDPE, 'feature_id'])
    facts = dict(method='replicates merged per condition, then cooltools dots and the loop pileup on the merged map; '
                        'the count again on every map drawn to equal cis contacts per chromosome',
                 positions=positions.object_id)
    loop_facts = dict(facts)
    reference = inputs['matrices'][0].facts.get('reference')
    if reference is not None:
        loop_facts['reference'] = reference
    where = 'result/condition_merged_loops'
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    s = write_table(ctx, f'{where}/summary.parquet', summary, facts, tsv=True)
    l = write_table(ctx, f'{where}/loops.parquet', loops, loop_facts, tsv=True)
    return outputs({'summary': s, 'loops': l}, facts={'summary': facts, 'loops': loop_facts},
                   stats={'nested_reused_jobs': saved, 'conditions': len(by_condition), 'merged': sum(len(v) > 1 for v in by_condition.values()),
                          'equal_depth_cis_contacts': int(sum(target.values())) if len(made) > 1 else None})

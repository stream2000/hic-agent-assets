"""Measurement verb: insulation depth at boundaries called in another sample (held out), per sample and per condition.

A boundary set is called where the insulation is strongest, so a sample measured at boundaries it took part in calling
reads high (selection bias, "double dipping"). Here the boundaries a sample is measured at are called in a different
sample: for a sample of the reference condition, the calling samples are the ones the plan names (`held_out_callers`:
the other samples of the condition and, with a registry series fact, the samples of other series at the same time); for
every other sample, all calling samples. A calling sample's own evaluable calls are the positions and it is not measured
on them. The depth is -log2 insulation score (larger = stronger boundary, as every boundary comparison of this set),
the median over the positions evaluable in every measured sample, one number per calling sample and measured sample
(by_caller), then the equal-weight mean over the calling samples (summary). A reference sample with no calling sample
keeps its own calls (the self-call), measured there, and the row says so (`flags: self_called_boundaries`).

`caller_only` names calling samples that are read only to call boundaries (maps added to the plan beside the selected
ones): they are measured nowhere."""
import numpy as np
import pandas as pd

from ._common import COORDS, evaluable_bins, identity, outputs, read_table, with_identity, write_table

SELF_CALLED = 'self_called_boundaries'
BY_CALLER = ['calling_sample', 'calling_condition', 'calling_rule', 'sample', 'condition', 'n_positions', 'n_calls',
             'median_depth', 'reference_median_depth', 'median_delta_depth', 'flags']
SUMMARY = ['condition', 'sample', 'boundary_source', 'n_callers', 'calling_samples', 'calling_rule', 'n_positions',
           'median_depth', 'depth_min', 'depth_max', 'reference_median_depth', 'median_delta_depth', 'flags']


def mean_of(values):
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def run(ctx, inputs, params):
    window = params['window']
    condition, calls, score, valid = {}, {}, {}, {}
    for obj in inputs['calls']:
        frame = read_table(obj.path)[0]
        calls[obj.facts['sample']] = frame.loc[frame.evaluable, COORDS].reset_index(drop=True)
    for obj in inputs['tracks']:
        frame = read_table(obj.path)[0]
        sample = obj.facts['sample']
        condition[sample] = obj.facts['condition']
        index = frame.set_index(COORDS).index
        score[sample] = pd.Series(-frame[f'log2_insulation_score_{window}'].to_numpy(float), index=index)   # depth
        valid[sample] = pd.Series(evaluable_bins(ctx, obj, frame, window, params['support_fraction']), index=index)
    base = params['reference_condition']
    named = {k: list(v or []) for k, v in (params.get('held_out_callers') or {}).items()}
    measurable = [s for s in score if s not in set(params.get('caller_only') or [])]
    reference = [s for s in measurable if condition[s] == base]
    called = {r: [a for a in named.get(r, []) if a in calls and a in score and a != r] for r in reference}
    alone = {r for r in reference if not called[r]}
    callers = list(dict.fromkeys([a for r in reference for a in called[r]] + sorted(alone, key=reference.index)))

    # the median depth of every measured sample at the evaluable calls of each calling sample, which is not measured there
    medians, counts, joint_n = {}, {}, {}
    for a in callers:
        where = pd.MultiIndex.from_frame(calls[a])
        measured = [s for s in measurable if s != a or a in alone]
        joint = np.logical_and.reduce([valid[s].reindex(where).fillna(False).to_numpy(bool) for s in measured])
        counts[a], joint_n[a] = len(where), int(joint.sum())
        medians[a] = {s: float(np.median(score[s].reindex(where).to_numpy(float)[joint])) if joint.any() else np.nan
                      for s in measured}

    def level(a):
        return mean_of([medians[a][r] for r in reference if r in medians[a]])

    rows = []
    for a in callers:
        for s, m in medians[a].items():
            own = a in alone and s == a
            rows.append(dict(calling_sample=a, calling_condition=condition[a], calling_rule='self' if own else (
                'replicate' if condition[a] == base else 'same_time_other_series'), sample=s, condition=condition[s],
                n_positions=joint_n[a], n_calls=counts[a], median_depth=m, reference_median_depth=level(a),
                median_delta_depth=m - level(a), flags=SELF_CALLED if own else ''))
    by_caller = pd.DataFrame(rows, columns=BY_CALLER)

    # one row per sample: the mean over the samples that call its boundaries and have a jointly evaluable position there
    def span(values, fn):
        values = [v for v in values if np.isfinite(v)]
        return float(fn(values)) if values else np.nan

    per_sample = {}
    for s in measurable:
        wanted = [s] if s in alone else called[s] if s in called else [a for a in callers if s in medians[a]]
        mine = [a for a in wanted if np.isfinite(medians[a].get(s, np.nan))]
        depth, ref = [medians[a][s] for a in mine], [level(a) for a in mine]
        self_called = s in alone
        flags = [SELF_CALLED] * self_called + ['callers_without_positions'] * (len(mine) < len(wanted))
        per_sample[s] = dict(
            condition=condition[s], sample=s, boundary_source='self_called' if self_called else 'held_out',
            n_callers=len(mine), calling_samples=';'.join(mine),
            calling_rule='self' if self_called else ';'.join(dict.fromkeys(
                'replicate' if condition[a] == base else 'same_time_other_series' for a in mine)),
            n_positions=int(np.median([joint_n[a] for a in mine])) if mine else 0,
            median_depth=mean_of(depth), depth_min=span(depth, min), depth_max=span(depth, max),
            reference_median_depth=mean_of(ref), median_delta_depth=mean_of([d - r for d, r in zip(depth, ref)]),
            flags=';'.join(flags))
    summary = []
    for cond in dict.fromkeys(condition[s] for s in measurable):
        members = [per_sample[s] for s in measurable if condition[s] == cond]
        said = lambda key: list(dict.fromkeys(x for m in members for x in m[key].split(';') if x))
        summary.append(dict(
            condition=cond, sample='', boundary_source='self_called' if all(SELF_CALLED in m['flags'] for m in members) else 'held_out',
            n_callers=len(said('calling_samples')), calling_samples=';'.join(said('calling_samples')),
            calling_rule=';'.join(said('calling_rule')), n_positions=int(np.median([m['n_positions'] for m in members])),
            median_depth=mean_of([m['median_depth'] for m in members]),
            depth_min=span([m['depth_min'] for m in members], min), depth_max=span([m['depth_max'] for m in members], max),
            reference_median_depth=mean_of([m['reference_median_depth'] for m in members]),
            median_delta_depth=mean_of([m['median_delta_depth'] for m in members]), flags=';'.join(said('flags'))))
        summary += members
    table = pd.DataFrame(summary, columns=SUMMARY)
    ident = identity(params, window_bp=int(window))
    facts = {'reference_condition': base, 'window': window, 'support_fraction': params['support_fraction'],
             'calling_samples': callers, 'self_called': sorted(alone), 'positions': dict(joint_n)}
    where = (f'result/held_out_boundary_depth/w{window}/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {'by_caller': write_table(ctx, where + 'by_caller.parquet', with_identity(by_caller, ident), facts, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet', with_identity(table, ident), facts, tsv=True)}
    return outputs(files, facts={'by_caller': facts, 'summary': facts},
                   stats={'n_callers': len(callers), 'n_self_called': len(alone)})

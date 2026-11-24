"""Standard verb: are fixed reference positions still called in each sample and condition?

A reference position is retained in a sample when one of that sample's evaluable calls starts within
match_tolerance_bins bins of it (inclusive; interval_relations.match_counts > 0). Per position: how many replicates of each
condition retain it, in all and in any of them, and each sample's own flag. Both tables hold rows of two levels, told by `level`: `condition` (the condition's own row, `sample` empty) and
`sample` (one row per sample), so a count over every row counts each position twice; filter one level. The summary gives, per condition
and sample, how many positions are retained in all / any replicate, the raw number of calls, and the evaluable
count against the reference condition's replicate mean. With `support` (measure_boundaries
values) the denominators are the positions evaluable in every measured sample, the same set as
compare_positions; without it every position counts. A position set with a `draw` column (random_positions) is
summarised draw by draw. Both tables name the sample the reference positions came from (reference_sample, the set's
sample fact; empty without one), so the rows of several reference samples can be told apart.
With tolerance_sweep_bins the positions are also matched at each of those tolerances: one block of rows per
tolerance, the main tolerance (match_tolerance_bins) first, each row naming its tolerance (tolerance_bp, an identity
column; tolerance_bins); used for the random baseline of a retention read at several tolerances.
Moved from boundary_change.run (retention part, unchanged)."""
import numpy as np
import pandas as pd

from ._common import COORDS, identity, match_chromosomes, one, outputs, read_table, with_identity, write_table
from .interval_relations import match_counts

FEATURE_COLUMNS = COORDS + ['condition', 'sample', 'level', 'n_replicates', 'evaluable', 'n_replicates_called',
                            'retained_all', 'retained_any']
SUMMARY_COLUMNS = ['condition', 'sample', 'level', 'n_replicates', 'n_reference', 'n_evaluable',
                   'n_retained_all', 'frac_retained_all', 'n_retained_any', 'frac_retained_any',
                   'n_called_raw', 'n_called_evaluable', 'reference_n_called_evaluable', 'relative_change_n_called_evaluable',
                   'threshold_rule', 'cutoff']


def retention(reference, joint, groups, called, raw_counts, evaluable_calls, thresholds, base):
    """boundary_change.run's retention part on one position set: (position rows, summary rows)."""
    reference_called = (float(np.mean([len(evaluable_calls[s]) for s in groups[base]]))
                        if base in groups else np.nan)

    def summarize(condition, sample, retained, n_reps, members):
        row = {'condition': condition, 'sample': sample, 'level': 'sample' if sample else 'condition', 'n_replicates': n_reps,
               'n_reference': len(reference), 'n_evaluable': int(joint.sum())}
        for label, flag in retained.items():
            row[f'n_retained_{label}'] = int((flag & joint).sum())
            row[f'frac_retained_{label}'] = float(flag[joint].mean()) if joint.any() else np.nan
        own = [len(evaluable_calls[s]) for s in members]
        row['n_called_raw'] = float(np.mean([raw_counts[s] for s in members]))
        row['n_called_evaluable'] = float(np.mean(own))
        row['reference_n_called_evaluable'] = reference_called
        row['relative_change_n_called_evaluable'] = row['n_called_evaluable'] / reference_called - 1
        rule, value = thresholds[sample] if sample else (None, None)
        row['threshold_rule'], row['cutoff'] = (str(rule) if rule is not None else None), value
        return row

    rows, summary = [], []
    for condition, members in groups.items():
        hits = np.array([called[s] for s in members])
        frame = reference[COORDS].copy()
        frame['condition'], frame['sample'], frame['level'], frame['n_replicates'] = condition, '', 'condition', len(members)
        frame['evaluable'] = joint
        frame['n_replicates_called'] = hits.sum(axis=0)
        frame['retained_all'], frame['retained_any'] = hits.all(axis=0), hits.any(axis=0)
        rows.append(frame)
        summary.append(summarize(condition, '', {'all': hits.all(axis=0), 'any': hits.any(axis=0)}, len(members), members))
        for sample in members:
            own = called[sample]
            rows.append(reference[COORDS].assign(condition=condition, sample=sample, level='sample', n_replicates=1, evaluable=joint,
                                                 n_replicates_called=own.astype(int), retained_all=own, retained_any=own))
            summary.append(summarize(condition, sample, {'all': own, 'any': own}, 1, [sample]))
    return pd.concat(rows, ignore_index=True)[FEATURE_COLUMNS], summary


def run(ctx, inputs, params):
    ref_obj = one(inputs, 'reference')
    reference = read_table(ref_obj.path)[0]
    width = int((reference.end - reference.start).iloc[0]) if len(reference) else 0
    tolerance = params['match_tolerance_bins'] * width
    sweep = [b for b in dict.fromkeys(params['tolerance_sweep_bins'] or []) if b != params['match_tolerance_bins']]
    groups, raw_counts, evaluable_calls, thresholds = {}, {}, {}, {}
    for obj in inputs['calls']:
        sample = obj.facts['sample']
        groups.setdefault(obj.facts['condition'], []).append(sample)
        calls = read_table(obj.path)[0]
        # The threshold each sample's calls were made with (call_boundaries records the actual cutoff).
        derivation = obj.facts.get('derivation', {})
        thresholds[sample] = (derivation.get('threshold'), derivation.get('cutoff'))
        raw_counts[sample] = len(calls)
        evaluable_calls[sample] = match_chromosomes(reference, calls.loc[calls.evaluable], ref_obj, obj)
    base = params['reference_condition']
    support = (pd.concat([match_chromosomes(reference, read_table(obj.path)[0], ref_obj, obj) for obj in inputs['support']], ignore_index=True)
               if inputs['support'] else None)

    def joint_of(part):
        if support is None:
            return np.ones(len(part), bool)
        index = pd.MultiIndex.from_frame(part[COORDS])
        return np.logical_and.reduce([rows.set_index(COORDS).evaluable.reindex(index).fillna(False).to_numpy(bool)
                                      for _, rows in support.groupby('sample', sort=False)])

    def tables(tolerance):
        if 'draw' in reference:
            features, summary = [], []
            for draw, part in reference.groupby('draw', sort=True):
                part = part.reset_index(drop=True)
                own = {s: match_counts(part, evaluable_calls[s], tolerance) > 0 for s in evaluable_calls}
                rows, sums = retention(part, joint_of(part), groups, own, raw_counts, evaluable_calls, thresholds, base)
                features.append(rows.assign(draw=draw))
                summary += [dict(row, draw=draw) for row in sums]
            # 0 positions drawn: an empty table with its columns (0 features, not judged)
            features = (pd.concat(features, ignore_index=True) if features
                        else pd.DataFrame(columns=FEATURE_COLUMNS + ['draw']))
            return features, pd.DataFrame(summary, columns=SUMMARY_COLUMNS + ['draw'])
        fixed = reference[COORDS].drop_duplicates().reset_index(drop=True)
        called = {s: match_counts(fixed, evaluable_calls[s], tolerance) > 0 for s in evaluable_calls}
        features, summary = retention(fixed, joint_of(fixed), groups, called, raw_counts, evaluable_calls, thresholds, base)
        return features, pd.DataFrame(summary, columns=SUMMARY_COLUMNS)

    features, summary = tables(tolerance)
    if sweep:   # one block per tolerance, the main one first; the tolerance is a column, not one identity value
        blocks = [(params['match_tolerance_bins'], features, summary)] + [(b, *tables(b * width)) for b in sweep]
        features = pd.concat([f.assign(tolerance_bp=b * width, tolerance_bins=b) for b, f, _ in blocks], ignore_index=True)
        summary = pd.concat([t.assign(tolerance_bp=b * width, tolerance_bins=b) for b, _, t in blocks], ignore_index=True)
    ident = identity(params, window_bp=params['window'], tolerance_bp=None if sweep else tolerance)
    # Which sample the reference positions came from (random positions drawn per sample A: A; boundaries of a pooled
    # reference map: the pool's name), so one A's rows are told apart from another's; empty without a sample fact.
    reference_sample = ref_obj.facts.get('sample') or ''
    features.insert(len(COORDS), 'reference_sample', reference_sample)
    summary.insert(0, 'reference_sample', reference_sample)
    if sweep:   # the tolerance first, where an identity column stands
        features, summary = [t[['tolerance_bp'] + [c for c in t if c != 'tolerance_bp']] for t in (features, summary)]
    facts = {'reference_set': ref_obj.object_id, 'reference_sample': reference_sample or None,
             'reference_condition': base, 'groups': groups,
             'window': params['window'], 'tolerance_bp': tolerance, 'tolerance_sweep_bins': sweep,
             'positions_derivation': ref_obj.facts.get('derivation')}
    feature_facts = dict(facts)
    if 'reference' in ref_obj.facts:
        feature_facts['reference'] = ref_obj.facts['reference']
    key = (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else
           params['result_key'] + '/' if params['result_key'] else '')
    where = f"result/set_retention/w{params['window']}/" + key
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    # Drawn positions (random_positions) give one row per drawn position, sample and draw: hundreds of MB as text,
    # read by nothing but the summary, so that table is kept as parquet only (the summary stays readable as TSV).
    drawn = 'draw' in reference
    files = {'features': write_table(ctx, where + 'features.parquet', with_identity(features, ident), feature_facts,
                                     tsv=not drawn),
             'summary': write_table(ctx, where + 'summary.parquet', with_identity(summary, ident), facts, tsv=True)}
    return outputs(files, facts={'features': feature_facts, 'summary': facts},
                   stats={'n_reference': len(reference), 'tolerance_bp': tolerance})

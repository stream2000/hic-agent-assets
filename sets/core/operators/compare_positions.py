"""Standard verb: conditions and samples against the reference condition at one fixed position set.

Per position and condition: equal-weight replicate mean insulation depth (-log2 insulation score, higher = stronger
boundary, as every boundary comparison of this set) minus the reference-condition mean (positive = stronger boundary,
negative = weaker), classified against reference replicate noise (the noise_quantile of all
pairwise |reference replicate differences| on the positions evaluable in every measured sample). The summary
gives, per condition and per sample, the median level and median change on those positions and how many
are weakened or strengthened beyond the noise. Groups come from the measured tables' sample and condition
columns. A position set with a `draw` column (random_positions) is compared draw by draw, one block of rows
per draw. Moved from boundary_change.run (noise part, unchanged); retention is set_retention. The bound and the
classes are replicate_noise's."""
import numpy as np
import pandas as pd

from ._common import COORDS, identity, one, outputs, read_table, with_identity, write_table
from .replicate_noise import DESCRIBE_COLUMNS, class_counts, classify, describe, noise_cutoff

POSITION_COLUMNS = COORDS + ['condition', 'n_replicates', 'evaluable', 'reference_mean_depth', 'mean_depth',
                             'delta_depth', 'noise_cutoff', 'class']
SUMMARY_COLUMNS = ['condition', 'sample', 'n_replicates', 'n_reference', 'n_evaluable', 'noise_cutoff',
                   'median_depth', 'median_delta_depth', 'n_weakened', 'frac_weakened', 'n_strengthened',
                   'frac_strengthened', *DESCRIBE_COLUMNS]


def groups_of(values):
    """{condition: [sample, ...]} in order of appearance, and the measured samples' rows by sample."""
    groups, own = {}, {}
    for name, rows in values.groupby('sample', sort=False):
        groups.setdefault(rows.condition.iloc[0], []).append(name)
        # Values read draw by draw (measure_boundaries on random_positions) repeat a position once per draw.
        own[name] = rows.drop_duplicates(COORDS).set_index(COORDS)
    return groups, own


def compare(reference, groups, own, base, quantile):
    """boundary_change.run's noise comparison on one position set: (position rows, summary rows)."""
    index = pd.MultiIndex.from_frame(reference[COORDS])
    score = {s: -frame['is'].reindex(index).to_numpy(float) for s, frame in own.items()}   # insulation depth
    valid = {s: frame['evaluable'].reindex(index).fillna(False).to_numpy(bool) for s, frame in own.items()}
    if base not in groups:
        raise ValueError(f"reference condition {base!r} has no measured sample; measured: {sorted(groups)}")
    # one reference replicate: no spread to take, the bound is NaN and every position is no_noise_bound
    # (replicate_noise); the depths and changes are still given
    joint = np.logical_and.reduce([valid[s] for s in valid])
    cutoff = noise_cutoff(score, groups[base], joint, quantile)
    base_mean = np.mean([score[s] for s in groups[base]], axis=0)

    def summarize(condition, sample, level, delta, n_reps):
        row = {'condition': condition, 'sample': sample, 'n_replicates': n_reps,
               'n_reference': len(reference), 'n_evaluable': int(joint.sum()), 'noise_cutoff': cutoff,
               'median_depth': float(np.median(level[joint])) if joint.any() else np.nan,
               'median_delta_depth': float(np.median(delta[joint])) if joint.any() else np.nan}
        counts = class_counts(delta, joint, cutoff)
        return {**row, **{f'{q}_{c}': counts[f'{q}_{c}'] for c in ('weakened', 'strengthened') for q in ('n', 'frac')},
                **describe(delta, joint, 'insulation depth change (-log2 insulation score)')}

    rows, summary = [], []
    for condition, members in groups.items():
        mean = np.mean([score[s] for s in members], axis=0)
        delta = mean - base_mean
        frame = reference[COORDS].copy()
        frame['condition'], frame['n_replicates'] = condition, len(members)
        frame['evaluable'] = joint
        frame['reference_mean_depth'], frame['mean_depth'], frame['delta_depth'] = base_mean, mean, delta
        frame['noise_cutoff'], frame['class'] = cutoff, classify(delta, joint, cutoff)
        rows.append(frame)
        summary.append(summarize(condition, '', mean, delta, len(members)))
        for sample in members:
            summary.append(summarize(condition, sample, score[sample], score[sample] - base_mean, 1))
    return pd.concat(rows, ignore_index=True), summary, cutoff


def run(ctx, inputs, params):
    ref_obj = one(inputs, 'reference')
    reference = read_table(ref_obj.path)[0]
    values = pd.concat([read_table(obj.path)[0] for obj in inputs['values']], ignore_index=True)
    groups, own = groups_of(values)
    base, window = params['reference_condition'], params['window']
    if reference.empty or values.empty:
        # 0 positions (or none measured, as measure_boundaries gives on 0 positions): empty tables with their
        # columns, 0 features, not judged
        draw = ['draw'] if 'draw' in reference else []
        positions, summary = (pd.DataFrame(columns=POSITION_COLUMNS + draw),
                              pd.DataFrame(columns=SUMMARY_COLUMNS + draw))
        cutoff = np.nan
    elif 'draw' in reference:
        positions, summary, cutoffs = [], [], []
        for draw, part in reference.groupby('draw', sort=True):
            rows, sums, cutoff = compare(part.reset_index(drop=True), groups, own, base, params['noise_quantile'])
            positions.append(rows.assign(draw=draw))
            summary += [dict(row, draw=draw) for row in sums]
            cutoffs.append(cutoff)
        positions = pd.concat(positions, ignore_index=True)
        summary = pd.DataFrame(summary, columns=SUMMARY_COLUMNS + ['draw'])
        cutoff = float(np.nanmedian(cutoffs)) if cutoffs else np.nan
    else:
        reference = reference[COORDS].drop_duplicates().reset_index(drop=True)
        positions, summary, cutoff = compare(reference, groups, own, base, params['noise_quantile'])
        positions, summary = positions[POSITION_COLUMNS], pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
    ident = identity(params, window_bp=window)
    cutoff = None if np.isnan(cutoff) else cutoff  # facts are JSON; NaN when no position is evaluable
    facts = {'reference_set': ref_obj.object_id, 'reference_condition': base, 'groups': groups, 'window': window,
             'noise_cutoff': cutoff, 'noise_quantile': params['noise_quantile'],
             'positions_derivation': ref_obj.facts.get('derivation')}
    key = (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else
           params['result_key'] + '/' if params['result_key'] else '')
    where = f'result/compare_positions/w{window}/' + key
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {'positions': write_table(ctx, where + 'positions.parquet', with_identity(positions, ident), facts, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet', with_identity(summary, ident), facts, tsv=True)}
    return outputs(files, facts={'positions': facts, 'summary': facts},
                   stats={'n_reference': len(reference), 'noise_cutoff': cutoff})

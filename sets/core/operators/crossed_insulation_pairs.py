"""Measurement verb: insulation change at boundaries one replicate called, measured in the other samples.

For every replicate A of the reference condition, A's evaluable calls are the positions and A itself is not
measured on them (no selection bias: a boundary is strongest in the map it was called in). On the positions
evaluable in every other sample, each sample's median insulation depth (-log2 insulation score, higher = stronger
boundary, as every boundary comparison of this set) is read. Pairs, one row each (delta positive = b's boundaries are
stronger, negative = weaker):

- across (a = A, b = a sample of another condition): b's median minus the mean median of the other reference
  replicates, on A's positions; with a single reference replicate there is no other control map to measure A's
  calls on, so the control level is A's own median there (level_from calling_replicate, the reading of every
  single-control boundary comparison and of the original median_delta_is: it favours the control, a boundary being
  strongest in the map it was called in, so a loss is overstated) instead of no number at all;
- within the reference (a, b two reference replicates): b's median on a's positions minus a's median on b's
  positions (each measured where the other called; with two reference replicates this is the only
  reference-to-reference number);
- within another condition (a, b two of its samples, on A's positions): b's median minus a's.

With `positions_condition` set to another condition, the positions come from each replicate A of that condition,
A is not measured, and the reference condition only gives the replicate baseline: within the reference (two of its
replicates, both on A's positions) b's median minus a's; across (a = a reference replicate, b = a sample of another
condition, on A's positions) b's median minus a's; within another condition as above. Every comparison is then on
the same positions, those called by replicates of `positions_condition`.

The pair value for the replicate rule (pair_contrast, distance, directional, within reference) is abs_delta.
The columns say what each number is. calling_control is the replicate whose calls are the positions (empty for a
within-reference pair, whose positions are two replicates' calls: positions_from lists both). level_median_depth is
the level the change is taken from and level_from says what it is: other_reference_replicates (the mean of the median
depth of the control replicates other than the calling control; in an `across` row sample_a is then the calling
control, NOT a measured sample, a_measured false, so the row is not a difference of sample_a to sample_b and not
donor-matched), calling_replicate (the single control replicate on its own calls) or sample_a (sample_a's own median:
within pairs, and every pair with positions_condition; a_measured true). median_depth_b is sample_b's own median
depth. A second table (values) gives each measured sample's insulation depth at each
of A's positions and whether the position is in the jointly evaluable set the medians are taken over, so every
median of the pair table is the median of that sample's depth over the rows with joint true. A third (sample_medians)
gives one median per sample per set of positions."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import COORDS, evaluable_bins, identity, outputs, read_table, with_identity, write_table

COLUMNS = ['condition_a', 'sample_a', 'condition_b', 'sample_b', 'condition', 'pair', 'positions_from', 'calling_control',
           'a_measured', 'n_positions', 'level_from', 'level_median_depth', 'median_depth_b', 'delta_median_depth',
           'abs_delta']
MEDIAN_COLUMNS = ['positions_from', 'sample', 'condition', 'n_positions', 'median_depth']
VALUE_COLUMNS = ['positions_from', 'chrom', 'start', 'end', 'sample', 'condition', 'insulation_depth', 'evaluable',
                 'joint']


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
    reference = [s for s in score if condition[s] == base]
    called_by = params.get('positions_condition') or base
    callers = [s for s in score if condition[s] == called_by]
    # a single reference replicate calling its own positions is also the control level on them (no other control map)
    # source: dispatcher decision U2 (D151, 2026-11-26): with one control replicate the self-called level is the standard reading; the row says level_from calling_replicate and the measure's limits state the bias toward loss [A640]
    alone = called_by == base and len(reference) == 1
    medians, counts, values = {}, {}, []
    for a in callers:
        where = pd.MultiIndex.from_frame(calls[a])
        measured = [s for s in score if s != a or alone]
        joint = np.logical_and.reduce([valid[s].reindex(where).fillna(False).to_numpy(bool) for s in measured])
        counts[a] = int(joint.sum())
        medians[a] = {}
        for s in measured:
            depth = score[s].reindex(where).to_numpy(float)
            medians[a][s] = float(np.median(depth[joint])) if joint.any() else np.nan
            values.append(calls[a].assign(positions_from=a, sample=s, condition=condition[s], insulation_depth=depth,
                                          evaluable=valid[s].reindex(where).fillna(False).to_numpy(bool), joint=joint))
    rows = []

    def row(a, b, pair, source, n, level, median_b, level_from='sample_a', calling=None):
        delta = median_b - level
        rows.append(dict(condition_a=condition[a], sample_a=a, condition_b=condition[b], sample_b=b,
                         condition=condition[b], pair=pair, positions_from=source,
                         calling_control=source if calling is None else calling,
                         a_measured=level_from != 'other_reference_replicates', n_positions=n, level_from=level_from,
                         level_median_depth=level, median_depth_b=median_b, delta_median_depth=delta,
                         abs_delta=abs(delta)))

    if called_by != base:
        # positions from the other condition's replicates: the reference replicates are all measured there
        for a in callers:
            for x, y in combinations(reference, 2):
                row(x, y, 'within_reference', a, counts[a], medians[a][x], medians[a][y])
            groups = {}
            for s in medians[a]:
                if condition[s] != base:
                    groups.setdefault(condition[s], []).append(s)
                    for x in reference:
                        row(x, s, 'across', a, counts[a], medians[a][x], medians[a][s])
            for members in groups.values():
                for x, y in combinations(members, 2):
                    row(x, y, 'within_condition', a, counts[a], medians[a][x], medians[a][y])
        return written(ctx, params, rows, values, base, window, counts, medians, condition)
    for a, b in combinations(reference, 2):
        row(a, b, 'within_reference', f'{a};{b}', min(counts[a], counts[b]), medians[b][a], medians[a][b], calling='')
    for a in reference:
        rest = [c for c in reference if c != a]
        level = float(np.mean([medians[a][c] for c in rest])) if rest else medians[a][a]
        level_from = 'other_reference_replicates' if rest else 'calling_replicate'
        groups = {}
        for s in medians[a]:
            if condition[s] != base:
                groups.setdefault(condition[s], []).append(s)
                row(a, s, 'across', a, counts[a], level, medians[a][s], level_from)
        for members in groups.values():
            for x, y in combinations(members, 2):
                row(x, y, 'within_condition', a, counts[a], medians[a][x], medians[a][y])
    return written(ctx, params, rows, values, base, window, counts, medians, condition)


def written(ctx, params, rows, values, base, window, counts, medians, condition):
    table = pd.DataFrame(rows, columns=COLUMNS)
    depths = pd.concat(values, ignore_index=True)[VALUE_COLUMNS] if values else pd.DataFrame(columns=VALUE_COLUMNS)
    ident = identity(params, window_bp=int(window))
    facts = {'reference_condition': base, 'window': window, 'support_fraction': params['support_fraction'],
             'positions': dict(counts), 'level_from': sorted(set(table['level_from'])) if len(table) else []}
    if params.get('positions_condition'):
        facts['positions_condition'] = params['positions_condition']
    where = (f'result/crossed_insulation_pairs/w{window}/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'pairs.parquet', with_identity(table, ident), facts, tsv=True)
    depth_path = write_table(ctx, where + 'values.parquet', with_identity(depths, ident), facts, tsv=True)
    held = pd.DataFrame([dict(positions_from=a, sample=s, condition=condition[s], n_positions=counts[a], median_depth=m)
                         for a, per in medians.items() for s, m in per.items()], columns=MEDIAN_COLUMNS)
    median_path = write_table(ctx, where + 'sample_medians.parquet', with_identity(held, ident), facts, tsv=True)
    return outputs({'pairs': path, 'values': depth_path, 'sample_medians': median_path},
                   facts={'pairs': facts, 'values': facts, 'sample_medians': facts}, stats={'n_pairs': len(table)})

"""Standard verb: the rate of a per-position flag within groups of positions defined by their retention status.

flags (overlap_intervals.flags on the reference positions) give each position a flag per right set; groups
(set_retention.features) give each position's status per sample (its own match) and per condition (retained
in any replicate). For every right set, the flag rate among all evaluable positions, and among the retained and
the lost ones of each sample and condition; the denominator is the positions evaluable in every measured
sample (set_retention's `evaluable`). With `universe` (overlap_intervals.flags on random_positions' candidate
bins) each group also gets its chance level: per draw, as many candidate bins on each chromosome as the group
has, uniformly without replacement (random_positions.draws), flagged the same way. Moved from
boundary_peak_overlap.by_reference_status (unchanged).

A second table compares the retained and the lost group of every sample and condition directly: the difference
of their flag rates, against the same difference after shuffling the retained/lost labels among the group's
evaluable positions (n_draws shuffles, the number retained kept): the central 95% of the shuffled differences and
p_retained_above_lost = (1 + #shuffled >= observed) / (1 + n_draws).

Each rates row also counts the group's positions WITHOUT the relation (n_without_relation, and its share of the group,
frac_without_relation) and their share of all the initial positions (n_initial: every position evaluable in every sample,
frac_of_initial_without_relation): "retained and without a peak" is the group's n minus its n with, set against both
denominators (the retained group and the initial positions), so the two readings of "how many have no peak" are not left
to be worked out from the others by hand.

Each row carries its reading (the written rules of the measures that read these tables, made a column): rates rows
with a chance level are above_random (observed above the random central 95%), below_random or within_random;
difference rows are retained_above_lost (above the shuffled central 95%), retained_below_lost or within_shuffle;
not_evaluable when a number is missing. Rates rows without a chance level have no reading."""
import numpy as np
import pandas as pd

from ._common import COORDS, identity, one, outputs, read_table, with_identity, write_table
from .random_positions import BASELINE_COLUMNS, baseline_row, draws


# From the core set's boundary_peak_overlap.py (the retired boundary_peak_overlap verb), unchanged.
CONDITION_RULE = "retained_in_any_replicate"
REPLICATE_RULE = "this_replicate"
RANDOM_COLUMNS = BASELINE_COLUMNS[BASELINE_COLUMNS.index("random_mean"):BASELINE_COLUMNS.index("p_floor") + 1]

RATE_COLUMNS = ['sample', 'condition', 'reference_status', 'right_condition', 'right_definition', 'flank_bp',
                'n_reference', 'n_with_relation', 'frac_with_relation', 'replicate_rule', 'n_without_relation',
                'frac_without_relation', 'n_initial', 'frac_of_initial_without_relation']
SETS = ['right_condition', 'right_definition']
DIFFERENCE_COLUMNS = ['sample', 'condition', 'right_condition', 'right_definition', 'flank_bp', 'replicate_rule',
                      'n_retained', 'n_lost', 'frac_retained', 'frac_lost', 'retained_minus_lost',
                      'shuffled_low', 'shuffled_high', 'n_shuffles', 'p_floor', 'p_retained_above_lost', 'reading']


SET_RATE_COLUMNS = ['set', 'group', 'right_condition', 'right_definition', 'flank_bp', 'n_parent', 'n_reference',
                    'n_with_relation', 'frac_with_relation']
SET_DIFFERENCE_COLUMNS = ['set', 'right_condition', 'right_definition', 'flank_bp', 'n_set', 'n_rest', 'frac_set',
                          'frac_rest', 'set_minus_rest', 'shuffled_low', 'shuffled_high', 'n_shuffles', 'p_floor',
                          'p_set_above_rest', 'reading']


def reading(observed, low, high, above, below, within):
    """Where an observed value falls against a central range (strictly above its high end, strictly below its low end,
    or within); not_evaluable when any of the three is missing."""
    if any(v is None or not np.isfinite(v) for v in (observed, low, high)):
        return 'not_evaluable'
    return above if observed > high else below if observed < low else within


def shuffled(flag, keep, retained, n_draws, seed):
    """Observed retained-minus-lost flag rate and its distribution with the labels shuffled among keep."""
    flag, retained = flag[keep], retained[keep]
    k, n = int(retained.sum()), len(flag)
    if k == 0 or k == n:
        return np.nan, np.array([])
    observed = flag[retained].mean() - flag[~retained].mean()
    rng = np.random.default_rng(seed)
    total = flag.sum()
    hits = np.array([flag[rng.choice(n, k, replace=False)].sum() for _ in range(n_draws)], float)
    return float(observed), hits / k - (total - hits) / (n - k)


def named_sets(inputs, params, flag_sets, bounds, keep, allowed, picks, chance, no_chance):
    """The flag rate of every named set of position_sets (members) and of the rest of its parent, each with the random
    expectation of its own size (when the universe is given), and the set against the rest with shuffled labels.
    Empty when no sets are given; a set that is its whole parent has no rest row and no comparison. A named set is a group like retained or lost: the same denominator (keep), the same
    draws; the difference table shuffles which parent positions are in the set."""
    if not inputs.get('sets'):
        return [], []
    members = read_table(one(inputs, 'sets').path)[0]
    rows, differences = [], []
    for name, frame in members.groupby('set', sort=False):
        inside = bounds.merge(frame[COORDS + ['member']], on=COORDS, how='left').member.fillna(False).to_numpy(bool) & keep
        whole = not (keep & ~inside).any()   # the set is its whole parent: there is no rest to compare it with
        for key, own in flag_sets:
            flag = own.has_relation.to_numpy(bool)
            groups = [('in_set', inside)] + ([] if whole else [('rest_of_parent', keep & ~inside)])
            for label, mask in groups:
                row = dict(set=name, group=label, right_condition=key[0], right_definition=key[1],
                           flank_bp=own.flank_bp.iloc[0], n_parent=int(keep.sum()), n_reference=int(mask.sum()),
                           n_with_relation=int((flag & mask).sum()),
                           frac_with_relation=float(flag[mask].mean()) if mask.any() else np.nan)
                if allowed is not None and mask.any():
                    pick = draws(allowed, bounds.loc[mask, COORDS], params['n_draws'], params['seed'])
                    baseline = baseline_row(row['frac_with_relation'], chance[key][pick].mean(axis=1))
                    row.update({column: baseline[column] for column in RANDOM_COLUMNS})
                    row['reading'] = reading(row['frac_with_relation'], row['random_low'], row['random_high'],
                                             'above_random', 'below_random', 'within_random')
                elif no_chance:
                    row['reading'] = 'not_evaluable'
                rows.append(row)
            if whole:
                continue
            observed, null = shuffled(flag, keep, inside, params['n_draws'], params['seed'])
            low, high = np.quantile(null, (0.025, 0.975)) if len(null) else (np.nan, np.nan)
            differences.append(dict(
                set=name, right_condition=key[0], right_definition=key[1], flank_bp=own.flank_bp.iloc[0],
                n_set=int(inside.sum()), n_rest=int((keep & ~inside).sum()),
                frac_set=float(flag[inside].mean()) if inside.any() else np.nan,
                frac_rest=float(flag[keep & ~inside].mean()) if (keep & ~inside).any() else np.nan,
                set_minus_rest=observed, shuffled_low=float(low), shuffled_high=float(high), n_shuffles=len(null),
                p_floor=1 / (1 + len(null)) if len(null) else np.nan,
                p_set_above_rest=float((1 + (null >= observed).sum()) / (1 + len(null))) if len(null) else np.nan,
                reading=reading(observed, low, high, 'set_above_rest', 'set_below_rest', 'within_shuffle')))
    return rows, differences


def run(ctx, inputs, params):
    flags = read_table(one(inputs, 'flags').path)[0]
    status = read_table(one(inputs, 'groups').path)[0]
    sets = list(flags.groupby(SETS, sort=False))
    # 0 reference positions flagged: the tables keep their columns and hold no rows (0 features, not judged)
    bounds = sets[0][1][COORDS].reset_index(drop=True) if sets else pd.DataFrame(columns=COORDS)
    by_condition = status.loc[status['sample'].eq('')]
    keep = bounds.merge(by_condition.drop_duplicates(COORDS)[COORDS + ['evaluable']], on=COORDS, how='left') \
        .evaluable.fillna(False).to_numpy(bool)

    def flag_of(rows):
        return bounds.merge(rows[COORDS + [params['status']]], on=COORDS, how='left')[params['status']] \
            .fillna(False).to_numpy(bool)

    groups = [('', '', 'all', keep, '')]
    splits = []
    for (sample, condition), rows in status.loc[status['sample'].ne('')].groupby(['sample', 'condition'], sort=False):
        matched = flag_of(rows)
        groups += [(sample, condition, 'retained', keep & matched, REPLICATE_RULE),
                   (sample, condition, 'lost', keep & ~matched, REPLICATE_RULE)]
        splits.append((sample, condition, matched, REPLICATE_RULE))
    for condition, rows in by_condition.groupby('condition', sort=False):
        matched = flag_of(rows)
        groups += [('', condition, 'retained', keep & matched, CONDITION_RULE),
                   ('', condition, 'lost', keep & ~matched, CONDITION_RULE)]
        splits.append(('', condition, matched, CONDITION_RULE))
    allowed = picks = chance = None
    universe = read_table(one(inputs, 'universe').path)[0] if inputs['universe'] else None
    no_chance = universe is not None and universe.empty   # 0 candidate bins: no chance level to draw
    if universe is not None and not universe.empty:
        chance = {key: rows.has_relation.to_numpy(bool) for key, rows in universe.groupby(SETS, sort=False)}
        allowed = next(iter(universe.groupby(SETS, sort=False)))[1][COORDS].reset_index(drop=True)
        picks = [draws(allowed, bounds.loc[mask, COORDS], params['n_draws'], params['seed']) if mask.any() else None
                 for *_, mask, _ in groups]
    rows = []
    for key, own in sets:
        flag = own.has_relation.to_numpy(bool)
        for index, (sample, sample_condition, state, mask, rule) in enumerate(groups):
            row = dict(sample=sample, condition=sample_condition, reference_status=state, right_condition=key[0],
                       right_definition=key[1], flank_bp=own.flank_bp.iloc[0], n_reference=int(mask.sum()),
                       n_with_relation=int((flag & mask).sum()),
                       frac_with_relation=float(flag[mask].mean()) if mask.any() else np.nan, replicate_rule=rule,
                       n_without_relation=int((~flag & mask).sum()),
                       frac_without_relation=float((~flag[mask]).mean()) if mask.any() else np.nan,
                       n_initial=int(keep.sum()),
                       frac_of_initial_without_relation=float((~flag & mask).sum() / keep.sum()) if keep.any() else np.nan)
            if picks is not None and picks[index] is not None:
                baseline = baseline_row(row['frac_with_relation'], chance[key][picks[index]].mean(axis=1))
                row.update({column: baseline[column] for column in RANDOM_COLUMNS})
                row['reading'] = reading(row['frac_with_relation'], row['random_low'], row['random_high'],
                                         'above_random', 'below_random', 'within_random')
            elif no_chance:
                row['reading'] = 'not_evaluable'
            rows.append(row)
    differences = []
    for key, own in sets:
        flag = own.has_relation.to_numpy(bool)
        for sample, condition, matched, rule in splits:
            observed, null = shuffled(flag, keep, matched, params['n_draws'], params['seed'])
            low, high = np.quantile(null, (0.025, 0.975)) if len(null) else (np.nan, np.nan)
            differences.append(dict(
                sample=sample, condition=condition, right_condition=key[0], right_definition=key[1],
                flank_bp=own.flank_bp.iloc[0], replicate_rule=rule, n_retained=int((keep & matched).sum()),
                n_lost=int((keep & ~matched).sum()),
                frac_retained=float(flag[keep & matched].mean()) if (keep & matched).any() else np.nan,
                frac_lost=float(flag[keep & ~matched].mean()) if (keep & ~matched).any() else np.nan,
                retained_minus_lost=observed, shuffled_low=float(low), shuffled_high=float(high), n_shuffles=len(null),
                p_floor=1 / (1 + len(null)) if len(null) else np.nan,
                p_retained_above_lost=float((1 + (null >= observed).sum()) / (1 + len(null))) if len(null) else np.nan,
                reading=reading(observed, low, high, 'retained_above_lost', 'retained_below_lost', 'within_shuffle')))
    set_rows, set_differences = named_sets(inputs, params, sets, bounds, keep, allowed, picks, chance, no_chance)
    window = flags['window_bp'].iloc[0] if 'window_bp' in flags and len(flags) else None
    ident = identity(params, window_bp=int(window) if window is not None else None)
    facts = {'flags': inputs['flags'][0].object_id, 'groups': inputs['groups'][0].object_id,
             'universe': [o.object_id for o in inputs['universe']], 'sets': [o.object_id for o in inputs.get('sets', [])],
             'status': params['status'],
             'n_draws': params['n_draws'], 'seed': params['seed']}
    where = 'result/group_rates/' + (f'w{window}/' if window is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'rates.parquet',
                       with_identity(pd.DataFrame(rows, columns=RATE_COLUMNS + RANDOM_COLUMNS + ['reading']), ident), facts, tsv=True)
    difference = write_table(ctx, where + 'retained_vs_lost.parquet',
                             with_identity(pd.DataFrame(differences, columns=DIFFERENCE_COLUMNS), ident), facts, tsv=True)
    set_rates = write_table(ctx, where + 'set_rates.parquet', with_identity(pd.DataFrame(
        set_rows, columns=SET_RATE_COLUMNS + RANDOM_COLUMNS + ['reading']), ident), facts, tsv=True)
    set_vs_rest = write_table(ctx, where + 'set_vs_rest.parquet', with_identity(
        pd.DataFrame(set_differences, columns=SET_DIFFERENCE_COLUMNS), ident), facts, tsv=True)
    return outputs({'rates': path, 'difference': difference, 'set_rates': set_rates, 'set_vs_rest': set_vs_rest},
                   facts={'rates': facts, 'difference': facts, 'set_rates': facts, 'set_vs_rest': facts}, stats={})

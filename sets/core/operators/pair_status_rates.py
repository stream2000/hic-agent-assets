"""Measurement verb: per pair of samples, the share of A's positions carrying a flag among those retained in B and
among those lost, and retained against lost with shuffled labels.

status: loop_pair_retention.status (per ordered pair, each loop of A retained in B or not; loop_index = the loop's row
in A's set). flags: overlap_intervals flags of the same per-sample sets against right sets (a loop's anchors are
'<loop_index>:1|2', the left set named by its sample); right_condition picks the right set. A loop is flagged at
both anchors (the primary reading) or at either (any). Per pair (A, B) and reading: n and share in the retained and
in the lost group, retained minus lost, and the same difference with the retained/lost labels shuffled among A's
loops (n_draws times, the number retained kept; group_rates.shuffled): central 95% and p_retained_above_lost, and its
reading (group_rates.reading): retained_above_lost (above the shuffled central 95%), retained_below_lost,
within_shuffle or not_evaluable."""
import numpy as np
import pandas as pd

from ._common import identity, one, outputs, read_table, with_identity, write_table
from .group_rates import reading, shuffled
from .right_choice import choose

COLUMNS = ['sample_a', 'condition_a', 'sample_b', 'condition_b', 'right_condition', 'flagged', 'n_retained', 'n_lost',
           'frac_retained', 'frac_lost', 'retained_minus_lost', 'shuffled_low', 'shuffled_high', 'n_shuffles', 'p_floor',
           'p_retained_above_lost', 'reading', 'right_condition_note', 'right_definition', 'definitions_not_used', 'n_right_input', 'n_right', 'flank_bp']


def run(ctx, inputs, params):
    status = read_table(one(inputs, 'status').path)[0]
    flags = read_table(one(inputs, 'flags').path)[0]
    flags, read_condition, condition_note = choose(flags, params['right_condition'], set(status.condition_a) | set(status.condition_b))
    used, others = '', []
    if len(flags):
        defs = list(dict.fromkeys(flags.right_definition.fillna('').astype(str)))
        used = str(params['right_definition']) if params['right_definition'] else defs[0]
        if used not in defs:
            raise ValueError(f"right_definition {used!r} is not one of the right sets of {params['right_condition']!r}: {defs}")
        flags = flags.loc[flags.right_definition.fillna('').astype(str).eq(used)]
        others = [d for d in defs if d != used]
    first = flags.iloc[0] if len(flags) else None
    size = {c: (int(first[c]) if first is not None and c in flags and pd.notna(first[c]) else None)
            for c in ('n_right_input', 'n_right', 'flank_bp')}
    has = flags.groupby(['sample', flags.feature_id.astype(str)])['has_relation'].any()
    rows = []
    for (a, b), part in status.groupby(['sample_a', 'sample_b'], sort=False):
        index = part.loop_index.astype(int).to_numpy()
        ends = [has.reindex(pd.MultiIndex.from_arrays([[a] * len(index), [f'{i}:{e}' for i in index]]))
                .fillna(False).to_numpy(bool) for e in (1, 2)]
        retained = part.retained.astype(bool).to_numpy()
        keep = np.ones(len(index), bool)
        for flagged, flag in (('both', ends[0] & ends[1]), ('any', ends[0] | ends[1])):
            observed, null = shuffled(flag, keep, retained, params['n_draws'], params['seed'])
            low, high = np.quantile(null, (0.025, 0.975)) if len(null) else (np.nan, np.nan)
            rows.append(dict(sample_a=a, condition_a=part.condition_a.iloc[0], sample_b=b,
                             condition_b=part.condition_b.iloc[0], right_condition=params['right_condition'],
                             flagged=flagged, n_retained=int(retained.sum()), n_lost=int((~retained).sum()),
                             frac_retained=float(flag[retained].mean()) if retained.any() else np.nan,
                             frac_lost=float(flag[~retained].mean()) if (~retained).any() else np.nan,
                             retained_minus_lost=observed, shuffled_low=float(low), shuffled_high=float(high),
                             n_shuffles=len(null), p_floor=1 / (1 + len(null)) if len(null) else np.nan,
                             p_retained_above_lost=float((1 + (null >= observed).sum()) / (1 + len(null))) if len(null) else np.nan,
                             reading=reading(observed, low, high, 'retained_above_lost', 'retained_below_lost',
                                             'within_shuffle'), right_condition_note=condition_note, right_definition=used, definitions_not_used='; '.join(others), **size))
    table = pd.DataFrame(rows, columns=COLUMNS)
    if 'tolerance_bp' in status and len(status):
        table.insert(0, 'tolerance_bp', status.tolerance_bp.iloc[0])
    facts = {'right_condition': params['right_condition'], 'right_definition': used, 'right_definitions_not_used': others, 'n_draws': params['n_draws'], 'seed': params['seed']}
    where = 'result/pair_status_rates/' + (params['result_key'] + '/' if params['result_key'] else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'rates.parquet', with_identity(table, identity(params)), facts, tsv=True)
    return outputs({'rates': path}, facts={'rates': facts}, stats={'n_pairs': int(len(table) / 2)})

"""Measurement verb: where a recovery condition lies against the reference and against the treated condition, from two
pair_contrast tables, as numbers.

`to_reference` is pair_contrast of the quantity with the reference (e.g. untreated) as reference; `to_treated` is
pair_contrast of the same quantity with the treated condition as reference. For the recovery condition, per analysis
(branch, window, seed: the identity columns both tables carry; their analysis labels differ), the row carries each
side's condition separation (T8b, D151: a described reading, never an outcome): the mean cross-condition difference and
its range over the cross-condition pairs (across_mean, across_min, across_max), the margin over the farthest
within-condition pair, and n pairs. The recovered fraction (recovery - treated) / (reference - treated) with its range over
replicate combinations is recovery_range's, beside it.

status: an internal code of the two sides (the card does not print it; no field source defines recovery classes):
back_to_reference (margin to the reference <= 0, to the treated > 0), partial (both > 0), none (to the reference > 0, to
the treated <= 0), not_separable (both <= 0); no_replicates / not_evaluable when either side is;
margin_sign_varies_over_seeds when either side's margin changes sign over the depth seeds. evidence: the two sides'
evidence notes (pair_contrast: a condition with a single sample), empty when both have replicates."""

import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .replicate_noise import NO_REPLICATES

KEYS = ('branch', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'depth_seed')
COLUMNS = ['condition', 'reference_condition', 'treated_condition', 'verdict_to_reference', 'margin_to_reference',
           'verdict_to_treated', 'margin_to_treated', 'mean_to_reference', 'min_to_reference', 'max_to_reference',
           'n_pairs_to_reference', 'mean_to_treated', 'min_to_treated', 'max_to_treated', 'n_pairs_to_treated', 'status',
           'evidence']
BEYOND, WITHIN = 'beyond_replicate_variation', 'within_replicate_variation'
# a code on the split halves alone (pair_contrast): read by the sign of its margin
BEYOND_HALVES, WITHIN_HALVES = 'beyond_split_half_noise', 'within_split_half_noise'
SIDE = {BEYOND: BEYOND, BEYOND_HALVES: BEYOND, WITHIN: WITHIN, WITHIN_HALVES: WITHIN}


def text(value):
    if pd.isna(value):
        return ''
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def status(to_reference, to_treated):
    if NO_REPLICATES in (to_reference, to_treated):
        return NO_REPLICATES
    if 'not_evaluable' in (to_reference, to_treated):
        return 'not_evaluable'
    if {'uncertain', 'margin_sign_varies_over_seeds'} & {to_reference, to_treated}:
        return 'margin_sign_varies_over_seeds'
    to_reference, to_treated = SIDE.get(to_reference, to_reference), SIDE.get(to_treated, to_treated)
    if to_reference == WITHIN:
        return 'back_to_reference' if to_treated == BEYOND else 'not_separable'
    return 'partial' if to_treated == BEYOND else 'none'


def run(ctx, inputs, params):
    def read(slot, condition):
        table = pd.concat([read_table(o.path)[0] for o in inputs[slot]], ignore_index=True)
        return table.loc[table.condition == condition]
    first, second = read('to_reference', params['recovery_condition']), read('to_treated', params['recovery_condition'])
    keys = [k for k in KEYS if k in first and k in second]
    for frame in (first, second):
        # Match on the text of each identity value; a missing one (no seed on the main branch) stays empty, and
        # a seed read back as a float (column with gaps) is written as the integer it is.
        frame[keys] = frame[keys].apply(lambda column: column.map(text))
    for frame in (first, second):
        for column in ('across_mean', 'across_min', 'across_max', 'n_across'):
            if column not in frame:
                frame[column] = float('nan')
        frame['evidence'] = frame['evidence'].fillna('') if 'evidence' in frame else ''
    merged = first.merge(second, on=keys, suffixes=('_ref', '_treated'))
    rows = [dict({k: r[k] for k in keys}, condition=params['recovery_condition'],
                 reference_condition=r['reference_condition_ref'], treated_condition=r['reference_condition_treated'],
                 verdict_to_reference=r['verdict_ref'], margin_to_reference=r['margin_ref'],
                 verdict_to_treated=r['verdict_treated'], margin_to_treated=r['margin_treated'],
                 mean_to_reference=r['across_mean_ref'], min_to_reference=r['across_min_ref'],
                 max_to_reference=r['across_max_ref'], n_pairs_to_reference=r['n_across_ref'],
                 mean_to_treated=r['across_mean_treated'], min_to_treated=r['across_min_treated'],
                 max_to_treated=r['across_max_treated'], n_pairs_to_treated=r['n_across_treated'],
                 status=status(r['verdict_ref'], r['verdict_treated']),
                 evidence='; '.join(dict.fromkeys(x for x in (r['evidence_ref'], r['evidence_treated']) if x)))
            for _, r in merged.iterrows()]
    table = pd.DataFrame(rows, columns=keys + COLUMNS)
    facts = {'recovery_condition': params['recovery_condition']}
    where = 'result/recovery_status/' + (params['result_key'] + '/' if params['result_key'] else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = {k: v for k, v in identity(params).items() if k not in table}
    path = write_table(ctx, where + 'status.parquet', with_identity(table, ident), facts, tsv=True)
    return outputs({'status': path}, facts={'status': facts},
                   stats={f'n_{k}': int(v) for k, v in table.status.value_counts().items()})

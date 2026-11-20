"""Measurement verb: how far a recovery condition came back, from two replicate-rule verdicts.

`to_reference` is pair_contrast of the quantity with the reference (e.g. untreated) as reference; `to_treated` is
pair_contrast of the same quantity with the treated condition as reference. For the recovery condition, per
analysis (branch, window, seed: the identity columns both tables carry; their analysis labels differ):
back_to_reference when it is within the reference's replicate variation and beyond the treated condition's;
partial when beyond both; none when beyond the reference's and within the treated's; not_separable when within
both (the quantity cannot tell reference and treated apart for this condition); no_replicates when either
verdict is (a single sample: the variation cannot be estimated); not_evaluable when either verdict is; uncertain when either verdict is uncertain (seeds disagree).

strength: how clear the class is, from the two verdicts' own strengths (pair_contrast: a verdict whose margin is
below its noise is marginal): marginal when either verdict is marginal (one more replicate pair could move it to the
other side, so the class could change); not_clear when the class is uncertain, not_evaluable or no_replicates; weak when either verdict is on the split
halves alone (beyond / within split-half noise: counting noise only, never clear) or is itself weak (one side judged on
split halves); else clear. A verdict
table without a strength column (an older one) gives an empty strength. evidence: the two verdicts' evidence notes
(pair_contrast: weak when a condition has a single sample), empty when both have replicates."""

import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .replicate_noise import NO_REPLICATES

KEYS = ('branch', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'depth_seed')
COLUMNS = ['condition', 'reference_condition', 'treated_condition', 'verdict_to_reference', 'margin_to_reference',
           'verdict_to_treated', 'margin_to_treated', 'status', 'strength_to_reference', 'strength_to_treated',
           'strength', 'evidence']
BEYOND, WITHIN = 'beyond_replicate_variation', 'within_replicate_variation'
# a verdict on the split halves alone (pair_contrast): read by its side, the class it gives is weak evidence at most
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
    if 'uncertain' in (to_reference, to_treated):
        return 'uncertain'
    to_reference, to_treated = SIDE.get(to_reference, to_reference), SIDE.get(to_treated, to_treated)
    if to_reference == WITHIN:
        return 'back_to_reference' if to_treated == BEYOND else 'not_separable'
    return 'partial' if to_treated == BEYOND else 'none'


def strength(status_, to_reference, to_treated, halves=False):
    if status_ in ('uncertain', 'not_evaluable', NO_REPLICATES):
        return 'not_clear'
    if '' in (to_reference, to_treated):
        return ''
    if 'marginal' in (to_reference, to_treated):
        return 'marginal'
    return 'weak' if halves or 'weak' in (to_reference, to_treated) else 'clear'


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
        if 'strength' not in frame:
            frame['strength'] = ''
        frame['strength'] = frame['strength'].fillna('')
        frame['evidence'] = frame['evidence'].fillna('') if 'evidence' in frame else ''
    merged = first.merge(second, on=keys, suffixes=('_ref', '_treated'))
    rows = [dict({k: r[k] for k in keys}, condition=params['recovery_condition'],
                 reference_condition=r['reference_condition_ref'], treated_condition=r['reference_condition_treated'],
                 verdict_to_reference=r['verdict_ref'], margin_to_reference=r['margin_ref'],
                 verdict_to_treated=r['verdict_treated'], margin_to_treated=r['margin_treated'],
                 status=status(r['verdict_ref'], r['verdict_treated']), strength_to_reference=r['strength_ref'],
                 strength_to_treated=r['strength_treated'],
                 strength=strength(status(r['verdict_ref'], r['verdict_treated']), r['strength_ref'], r['strength_treated'],
                                   halves=bool({r['verdict_ref'], r['verdict_treated']} & {BEYOND_HALVES, WITHIN_HALVES})),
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

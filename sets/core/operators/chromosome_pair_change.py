"""Per condition, the chromosome-pair observed / expected of its samples pooled, against the control's pooled the same
way: a table step over the pairs table of chromosome_pair_contacts (no pixels read).

Pooling = summing the samples' raw chromosome x chromosome counts. The pairs table carries, per sample and pair, the
observed contacts, the two chromosomes' trans contacts (T_i, T_j) and all trans contacts N in scope, and each of these
is a sum over the matrix, so the pooled matrix's observed, T_i, T_j and N are the sums over the condition's samples;
the selected expected model is evaluated on the pooled numbers. This is exactly the
O/E of the summed matrices. log2_ratio = log2(O/E of the condition / O/E of the control); descriptive, no test."""
import numpy as np
import pandas as pd

from ._common import output, read_table, write_table
from .chromosome_pair_contacts import EXPECTED_SUM, PRODUCT, expected_pairs, expected_sum_note

FOLDER = 'result/chromosome_pairs'
COLUMNS = ['condition', 'reference_condition', 'chrom1', 'chrom2', 'n_samples', 'n_reference_samples',
           'observed', 'expected', 'oe', 'observed_reference', 'expected_reference', 'oe_reference', 'log2_ratio']


def pooled(frame, model=PRODUCT):
    """Per condition and pair: n_samples and the pooled observed, expected and O/E."""
    rows = []
    for condition, part in frame.groupby('condition', sort=False, dropna=False):
        samples = part['sample'].nunique()
        sums = part.groupby(['chrom1', 'chrom2'], sort=False)[['observed', 'trans1', 'trans2', 'trans_total']].sum()
        if model == PRODUCT:
            expected_counts = sums.trans1.astype(float) * sums.trans2 / (2.0 * sums.trans_total)
        else:
            margins = pd.concat([sums.trans1.droplevel('chrom2'), sums.trans2.droplevel('chrom1')])
            margins = margins[~margins.index.duplicated()]
            index = {chrom: i for i, chrom in enumerate(margins.index)}
            fitted = expected_pairs(margins.to_numpy(dtype=float), float(sums.trans_total.iloc[0]), model)
            expected_counts = pd.Series([fitted[index[c1], index[c2]] for c1, c2 in sums.index], index=sums.index)
        for (c1, c2), observed, expected in zip(sums.index, sums.observed, expected_counts):
            rows.append(dict(condition=condition, chrom1=c1, chrom2=c2, n_samples=samples, observed=int(observed),
                             expected=expected, oe=observed / expected if expected else np.nan))
    return pd.DataFrame(rows, columns=['condition', 'chrom1', 'chrom2', 'n_samples', 'observed', 'expected', 'oe'])


def run(ctx, inputs, params):
    reference = params['reference_condition']
    frames = [read_table(obj.path)[0] for obj in inputs['pairs']]
    pairs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    conditions = list(dict.fromkeys(pairs['condition'])) if len(pairs) else []
    if reference not in conditions:
        raise ValueError(f'reference_condition {reference!r} has no samples in the pairs table '
                         f'(conditions: {", ".join(map(str, conditions)) or "none"})')
    model = params.get('expected', PRODUCT)
    pool = pooled(pairs, model)
    notes = [expected_sum_note(f'condition {condition}', rows.expected, rows.observed.sum(), model)
             for condition, rows in pool.groupby('condition', sort=False, dropna=False)]
    ref = pool[pool.condition == reference].drop(columns='condition').rename(
        columns={'n_samples': 'n_reference_samples', 'observed': 'observed_reference',
                 'expected': 'expected_reference', 'oe': 'oe_reference'})
    change = pool[pool.condition != reference].merge(ref, on=['chrom1', 'chrom2'], how='left', validate='many_to_one')
    change['reference_condition'] = reference
    ratio = change['oe'] / change['oe_reference']
    change['log2_ratio'] = np.log2(ratio.where(ratio > 0))
    (ctx.staging / FOLDER).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, f'{FOLDER}/change.parquet', change[COLUMNS], tsv=True)
    (ctx.staging / FOLDER / 'README_change.md').write_text(
        'change.tsv: per condition other than the control, the raw counts of its samples summed (pooled): observed, '
        f'expected and oe under the {model} model on the pooled counts. The same for the '
        f'control {reference} (observed_reference, expected_reference, oe_reference); log2_ratio = log2(oe / '
        'oe_reference). Read the descriptive ratio alongside the replicate spread in pairs.tsv.\n\n'
        + ' '.join(notes) + '\n')
    return output('change', path, stats={'settings': {EXPECTED_SUM: ' '.join(notes)}})

"""Per condition, the chromosome-pair observed / expected of its samples pooled, against the control's pooled the same
way: a table step over the pairs table of chromosome_pair_contacts (no pixels read).

Pooling = summing the samples' raw chromosome x chromosome counts. The pairs table carries, per sample and pair, the
observed contacts, the two chromosomes' trans contacts (T_i, T_j) and all trans contacts N in scope, and each of these
is a sum over the matrix, so the pooled matrix's observed, T_i, T_j and N are the sums over the condition's samples;
the expected is the same formula, T_i T_j / 2N (Lieberman-Aiden et al. 2009), on the pooled numbers. This is exactly the
O/E of the summed matrices. log2_ratio = log2(O/E of the condition / O/E of the control); descriptive, no test."""
import numpy as np
import pandas as pd

from ._common import output, read_table, write_table

FOLDER = 'result/chromosome_pairs'
COLUMNS = ['condition', 'reference_condition', 'chrom1', 'chrom2', 'n_samples', 'n_reference_samples',
           'observed', 'expected', 'oe', 'observed_reference', 'expected_reference', 'oe_reference', 'log2_ratio']


def pooled(frame):
    """Per condition and pair: n_samples and the pooled observed, expected and O/E."""
    rows = []
    for condition, part in frame.groupby('condition', sort=False, dropna=False):
        samples = part['sample'].nunique()
        for (c1, c2), g in part.groupby(['chrom1', 'chrom2'], sort=False):
            observed, t1, t2, total = (float(g[c].sum()) for c in ('observed', 'trans1', 'trans2', 'trans_total'))
            expected = t1 * t2 / (2 * total) if total else np.nan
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
    pool = pooled(pairs)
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
        'the expected of Lieberman-Aiden et al. 2009 on the pooled counts (T_i T_j / 2N) and oe; the same for the '
        f'control {reference} (observed_reference, expected_reference, oe_reference); log2_ratio = log2(oe / '
        'oe_reference). Descriptive, no test: read it against the replicate spread of pairs.tsv.\n')
    return output('change', path, facts={})

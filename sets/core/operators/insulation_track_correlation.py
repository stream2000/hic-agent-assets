"""Pearson correlation between the insulation tracks of every pair of samples.

The track is the cooltools log2 insulation score of one window, one value per bin. For a pair of samples the
correlation is Pearson's r over the bins whose score is finite in both samples (cooltools leaves a bad bin NaN), all
analysed chromosomes together. Nothing is smoothed, binned further or restricted to boundaries. One row per pair
(each pair once, in the order the samples come)."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import COORDS, identity, outputs, read_table, with_identity, write_table

COLUMNS = ['sample_a', 'condition_a', 'sample_b', 'condition_b', 'pair', 'n_bins', 'r']


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else np.nan


def run(ctx, inputs, params):
    window = int(params['window'])
    column = f'log2_insulation_score_{window}'
    score, condition = {}, {}
    for obj in inputs['tracks']:
        frame = read_table(obj.path)[0]
        if column not in frame:
            raise ValueError(f"the insulation track of {obj.facts['sample']} has no window {window}")
        index = pd.MultiIndex.from_frame(frame[COORDS].astype({'chrom': str}))
        score[obj.facts['sample']] = pd.Series(frame[column].to_numpy(float), index=index)
        condition[obj.facts['sample']] = obj.facts.get('condition')
    rows = []
    for a, b in combinations(score, 2):
        both = pd.concat([score[a], score[b]], axis=1, join='inner').dropna()
        x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
        rows.append(dict(sample_a=a, condition_a=condition[a], sample_b=b, condition_b=condition[b],
                         pair='within_condition' if condition[a] == condition[b] else 'across_conditions',
                         n_bins=len(both), r=pearson(x, y) if len(both) > 2 else np.nan))
    table = with_identity(pd.DataFrame(rows, columns=COLUMNS), identity(params, window_bp=window))
    facts = dict(window=window, method='pearson', samples=list(score),
                 bins='finite in both samples, all analysed chromosomes together')
    (ctx.staging / 'result/insulation_track_correlation').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, 'result/insulation_track_correlation/correlation.parquet', table, facts, tsv=True)
    return outputs({'correlation': path}, facts={'correlation': facts},
                   stats={'n_samples': len(score), 'n_pairs': len(rows)})

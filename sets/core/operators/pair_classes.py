"""Measurement verb: each fixed position, one sample against one sample, judged against the reference replicates'
own spread on the same scale.

values: per-position readings (feature_values: feature_id, sample, condition, metric, value), one metric. A position
is evaluable when the reading is finite (and positive with log2) in every sample; only those are used. The bound is
the noise_quantile of |x_a - x_b| over the evaluable positions and every pair of reference replicates (single
replicate against single replicate). Every other pair is compared on that same scale:

- across (a = a reference replicate, b = a sample of another condition): delta = x_b - x_a per position, classed
  weakened (delta < -bound), within_noise, strengthened (delta > bound); counts and fractions, n_not_weakened =
  within_noise + strengthened (the positions back within the replicates' spread or above);
- within_condition (two samples of the same other condition): the share of positions with |delta| > bound, the
  number of positions two same-condition samples already seem to differ at;
- within_reference: the pairs the bound is taken from (their share beyond is 1 - noise_quantile by construction,
  not a baseline).

reading, per condition: every across pair's weakened share above every within_condition pair's beyond share ->
weakened_beyond_replicates; every across pair's strengthened share above -> strengthened_beyond_replicates; else
uncertain; not_evaluable without a within_condition pair or without reference pairs. Descriptive with two replicates.
With fewer than two reference replicates there is no bound: positions are no_noise_bound and every count is NaN.
The bound and the classes are replicate_noise's.

consistent, per condition: the positions evaluable in every across pair of that condition (its samples against every
reference replicate), and how many of them are weakened in every one of those pairs, strengthened in every one, or
neither (NaN without a bound). A question "how many positions changed in every pair" is answered from this table, not by script
(verify-custardpy pb-1/pb-2 11-15; boundary_classes delivers the same table for boundaries)."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .replicate_noise import DESCRIBE_COLUMNS, NO_BOUND_WORDS, NO_REPLICATES, class_counts, classify, describe, noise_cutoff

PAIR_COLUMNS = ['pair', 'sample_a', 'condition_a', 'sample_b', 'condition_b', 'metric', 'n_positions', 'n_evaluable',
                'noise_cutoff', 'median_delta', 'n_weakened', 'frac_weakened', 'n_within_noise', 'frac_within_noise',
                'n_strengthened', 'frac_strengthened', 'n_not_weakened', 'frac_not_weakened', 'frac_beyond',
                *DESCRIBE_COLUMNS]
READING_COLUMNS = ['reference_condition', 'condition', 'metric', 'n_across', 'across_frac_weakened_min',
                   'across_frac_strengthened_min', 'n_within_condition', 'within_condition_frac_beyond_max', 'reading']
CONSISTENT_COLUMNS = ['condition', 'n_across_pairs', 'n_evaluable', 'n_weakened_every_pair', 'frac_weakened_every_pair',
                      'n_strengthened_every_pair', 'frac_strengthened_every_pair', 'n_other', 'frac_other',
                      'not_evaluable']
POSITION_COLUMNS = ['feature_id', 'region_id', 'sample_a', 'condition_a', 'sample_b', 'condition_b', 'value_a',
                    'value_b', 'delta', 'noise_cutoff', 'class']


def consistent(positions):
    """One row per condition_b of the across pairs: see the module text."""
    rows = []
    for condition, part in positions.groupby('condition_b', sort=False):
        cls = part.pivot_table(index=['feature_id', 'region_id'], columns=['sample_a', 'sample_b'], values='class',
                               aggfunc='first')
        cls = cls.loc[cls.notna().all(axis=1) & cls.ne('not_evaluable').all(axis=1)]
        n_pairs = part[['sample_a', 'sample_b']].drop_duplicates().shape[0]
        n = len(cls)
        if cls.eq('no_noise_bound').any(axis=None):
            # no bound, no classes: the class counts are NaN (never 0) and say why; the evaluable count is known
            rows.append(dict(condition=condition, n_across_pairs=n_pairs, n_evaluable=n,
                             **{c: np.nan for c in CONSISTENT_COLUMNS[3:-1]}, not_evaluable=NO_BOUND_WORDS))
            continue
        weak, strong = int(cls.eq('weakened').all(axis=1).sum()), int(cls.eq('strengthened').all(axis=1).sum())
        share = lambda k: k / n if n else np.nan
        rows.append(dict(condition=condition, n_across_pairs=n_pairs,
                         n_evaluable=n, n_weakened_every_pair=weak, frac_weakened_every_pair=share(weak),
                         n_strengthened_every_pair=strong, frac_strengthened_every_pair=share(strong),
                         n_other=n - weak - strong, frac_other=share(n - weak - strong), not_evaluable=''))
    return pd.DataFrame(rows, columns=CONSISTENT_COLUMNS)


def run(ctx, inputs, params):
    values = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True)
    values = values.loc[values.metric.eq(params['metric'])]
    if 'region_id' not in values:
        values['region_id'] = ''
    keys = ['feature_id', 'region_id']
    wide = values.groupby(keys + ['sample'], sort=False, dropna=False)['value'].first().unstack('sample')
    samples = list(values['sample'].drop_duplicates())
    wide = wide[samples]
    condition = values.drop_duplicates('sample').set_index('sample').condition.to_dict()
    reference = params['reference_condition']
    x = wide.to_numpy(float)
    if params['log2']:
        with np.errstate(divide='ignore', invalid='ignore'):
            x = np.where(x > 0, np.log2(x), np.nan)
    joint = np.isfinite(x).all(axis=1)
    col = {s: x[:, i] for i, s in enumerate(samples)}
    refs = [s for s in samples if condition[s] == reference]
    cutoff = noise_cutoff(col, refs, joint, params['noise_quantile'])
    scale = f"log2 fold change of {params['metric']}" if params['log2'] else f"difference of {params['metric']}"
    rows, positions = [], []

    def pair_row(kind, a, b):
        delta = col[b] - col[a]
        rows.append(dict(pair=kind, sample_a=a, condition_a=condition[a], sample_b=b, condition_b=condition[b],
                         metric=params['metric'], n_positions=len(delta), n_evaluable=int(joint.sum()),
                         noise_cutoff=cutoff, median_delta=float(np.median(delta[joint])) if joint.any() else np.nan,
                         **class_counts(delta, joint, cutoff, beyond=True),
                         **describe(delta, joint, scale)))
        if kind == 'across':
            positions.append(wide.index.to_frame(index=False).assign(
                sample_a=a, condition_a=condition[a], sample_b=b, condition_b=condition[b], value_a=col[a],
                value_b=col[b], delta=delta, noise_cutoff=cutoff, **{'class': classify(delta, joint, cutoff)}))

    for a, b in combinations(refs, 2):
        pair_row('within_reference', a, b)
    others = [c for c in dict.fromkeys(condition[s] for s in samples) if c != reference]
    readings = []
    for c in others:
        members = [s for s in samples if condition[s] == c]
        for a in refs:
            for b in members:
                pair_row('across', a, b)
        for a, b in combinations(members, 2):
            pair_row('within_condition', a, b)
        across = [r for r in rows if r['pair'] == 'across' and r['condition_b'] == c]
        within = [r for r in rows if r['pair'] == 'within_condition' and r['condition_b'] == c]
        weak = min((r['frac_weakened'] for r in across), default=np.nan)
        strong = min((r['frac_strengthened'] for r in across), default=np.nan)
        beyond = max((r['frac_beyond'] for r in within), default=np.nan)
        if across and (len(refs) < 2 or len(members) < 2):
            reading = NO_REPLICATES   # one sample in the reference or in this condition: no bound to judge against
        elif not within or not np.isfinite(cutoff) or not across:
            reading = 'not_evaluable'
        elif weak > beyond:
            reading = 'weakened_beyond_replicates'
        elif strong > beyond:
            reading = 'strengthened_beyond_replicates'
        else:
            reading = 'uncertain'
        readings.append(dict(reference_condition=reference, condition=c, metric=params['metric'], n_across=len(across),
                             across_frac_weakened_min=weak, across_frac_strengthened_min=strong,
                             n_within_condition=len(within), within_condition_frac_beyond_max=beyond, reading=reading))
    ident = identity(params, window_bp=params.get('window'))
    bound = None if np.isnan(cutoff) else cutoff  # facts are JSON
    facts = {'reference_condition': reference, 'metric': params['metric'], 'noise_cutoff': bound,
             'noise_quantile': params['noise_quantile'], 'log2': params['log2']}
    key = (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else
           params['result_key'] + '/' if params['result_key'] else '')
    if params.get('window') is not None:
        key += f"w{params['window']}/"
    where = 'result/pair_classes/' + key
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    frames = {'pairs': pd.DataFrame(rows, columns=PAIR_COLUMNS), 'reading': pd.DataFrame(readings, columns=READING_COLUMNS),
              'positions': pd.concat(positions, ignore_index=True)[POSITION_COLUMNS] if positions else
              pd.DataFrame(columns=POSITION_COLUMNS)}
    frames['consistent'] = consistent(frames['positions'])
    files = {name: write_table(ctx, where + name + '.parquet', with_identity(frame, ident), facts, tsv=True)
             for name, frame in frames.items()}
    return outputs(files, facts={name: facts for name in files},
                   stats={'noise_cutoff': bound, 'n_evaluable': int(joint.sum())})

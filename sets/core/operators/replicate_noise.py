"""The reference replicates' own spread as the bound of a change, one rule for every verb that classes positions.

noise_cutoff: the noise_quantile of |x_a - x_b| over the positions evaluable in every sample and every pair of
reference replicates; NaN with fewer than two replicates (no spread to take) or no evaluable position.
classify / class_counts: a change delta is weakened beyond the bound (delta < -bound), within_noise (|delta| <=
bound) or strengthened beyond it (delta > bound): every reading these verbs class is one where higher = stronger
(loop strength, insulation depth = -log2 insulation score), so a fall is always weaker. A position not
evaluable is not_evaluable; with no bound every evaluable position is no_noise_bound and every count is NaN, never
0 (a count of 0 would read as "nothing changed"). Used by compare_positions, compare_loops and pair_classes.
describe: what every such verb gives beside the classes, and the whole answer when there is no bound (one reference
replicate; the lead 11-15: without replicates the noise cannot be estimated, so positions are not classed, the
changes are described): how many evaluable positions went up and down (bound 0, the direction alone), and the
median and quartiles of the change, on the verb's own scale (delta_scale)."""
from itertools import combinations

import numpy as np

CLASSES = ('weakened', 'within_noise', 'strengthened', 'not_weakened')
# The verdict of every replicate-variation judgment when a condition it needs has fewer than two samples: the
# numbers are still given, the variation cannot be estimated (coach 11-15: one control, no replicates -> say so,
# do not fail). Distinct from not_evaluable, which is a missing or non-finite value with replicates present.
NO_REPLICATES = 'no_replicates'
NO_REPLICATES_WORDS = 'no replicates, cannot be estimated'
DESCRIBE_COLUMNS = ['delta_scale', 'direction_bound', 'n_increased', 'n_decreased', 'delta_q25', 'delta_median',
                    'delta_q75']
NO_BOUND_WORDS = 'no replicates, so the noise cannot be estimated and positions are not classed'


def describe(delta, evaluable, scale):
    """The change described without a bound: counts by direction (delta above / below 0) over the evaluable
    positions, and the change's quartiles; scale names its unit (e.g. 'log2 fold change')."""
    d = np.asarray(delta, float)[np.asarray(evaluable, bool)]
    q = np.quantile(d, [0.25, 0.5, 0.75]) if len(d) else [np.nan] * 3
    return {'delta_scale': scale, 'direction_bound': 0.0, 'n_increased': int((d > 0).sum()),
            'n_decreased': int((d < 0).sum()), 'delta_q25': float(q[0]), 'delta_median': float(q[1]),
            'delta_q75': float(q[2])}


def noise_cutoff(values, replicates, evaluable, quantile):
    """values: {sample: per-position array}; replicates: the reference condition's samples."""
    pairs = list(combinations(replicates, 2))
    noise = np.concatenate([np.abs(values[a] - values[b])[evaluable] for a, b in pairs]) if pairs else np.empty(0)
    return float(np.quantile(noise, quantile)) if len(noise) else np.nan


def flags(delta, cutoff):
    """{class: bool array} on delta; not_weakened = within_noise or strengthened."""
    toward = -np.asarray(delta, float)
    return {'weakened': toward > cutoff, 'within_noise': np.abs(toward) <= cutoff,
            'strengthened': toward < -cutoff, 'not_weakened': toward <= cutoff}


def classify(delta, evaluable, cutoff):
    """Each position's class."""
    if np.isnan(cutoff):
        return np.where(~evaluable, 'not_evaluable', 'no_noise_bound')
    flag = flags(delta, cutoff)
    return np.where(~evaluable, 'not_evaluable', np.where(flag['weakened'], 'weakened',
                    np.where(flag['strengthened'], 'strengthened', 'within_noise')))


def class_counts(delta, evaluable, cutoff, beyond=False):
    """n_<class> and frac_<class> over the evaluable positions (frac NaN when none is evaluable); with beyond, also
    frac_beyond, the share with |delta| > bound."""
    if np.isnan(cutoff):
        row = {f'{q}_{c}': np.nan for c in CLASSES for q in ('n', 'frac')}
        return {**row, **({'frac_beyond': np.nan} if beyond else {})}
    row, any_ = {}, evaluable.any()
    for name, flag in flags(delta, cutoff).items():
        row[f'n_{name}'] = int((flag & evaluable).sum())
        row[f'frac_{name}'] = float(flag[evaluable].mean()) if any_ else np.nan
    if beyond:
        row['frac_beyond'] = float((np.abs(np.asarray(delta, float)) > cutoff)[evaluable].mean()) if any_ else np.nan
    return row

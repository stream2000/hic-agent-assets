"""Class x A/B-transition enrichment: for each boundary class of the multifactor classifier, the share of its boundaries within
transition_tolerance_bp of an A/B transition of one sample's PC1, against the same share for random subsets of the accepted
boundaries of the same size (the random baseline of chance_baseline: baseline_row) and against the other classes."""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from ._common import COORDS, match_chromosomes, one, outputs, read_table, short_of, write_table
from .interval_relations import match_counts
from .random_positions import BASELINE_COLUMNS, baseline_row

COLUMNS = ['sample', 'condition', 'classification', 'n_accepted', 'n_class', 'n_near', 'frac_near', 'n_rest', 'n_rest_near',
           'frac_rest_near', 'fold_over_rest', 'odds_ratio', 'p_association', 'tolerance_bp', 'min_n', 'not_evaluable']


MIN_BOUNDARIES = 1


def near_flags(boundaries, transitions, tolerance):
    return match_counts(boundaries[COORDS].reset_index(drop=True), transitions[COORDS], tolerance) > 0


def class_rows(accepted, near, labels, tolerance, n_draws, seed, sample, condition):
    """One row per class (and its random baseline rows): near is the per-accepted-boundary flag."""
    rows, baselines = [], []
    n_all = len(accepted)
    for class_i, label in enumerate(labels):
        inside = accepted.classification.eq(label).to_numpy()
        n_class, n_near = int(inside.sum()), int((inside & near).sum())
        n_rest, n_rest_near = int((~inside).sum()), int((~inside & near).sum())
        ratio = lambda k, n: k / n if n else np.nan
        frac, rest = ratio(n_near, n_class), ratio(n_rest_near, n_rest)
        odds, p = fisher_exact([[n_near, n_class - n_near], [n_rest_near, n_rest - n_rest_near]]) if n_all else (np.nan, np.nan)
        rows.append(dict(sample=sample, condition=condition, classification=label, n_accepted=n_all, n_class=n_class,
                         n_near=n_near, frac_near=frac, n_rest=n_rest, n_rest_near=n_rest_near, frac_rest_near=rest,
                         fold_over_rest=frac / rest if rest else np.nan, odds_ratio=float(odds), p_association=float(p),
                         tolerance_bp=int(tolerance), min_n=MIN_BOUNDARIES, not_evaluable=''))
        short = short_of(n_class, MIN_BOUNDARIES, 'boundaries', 'a share of the class')
        if short:       # a class with no accepted boundary: the row says so, its share and fold stay empty
            rows[-1].update(min_n=short['min_n'], not_evaluable=short['not_evaluable'])
        rng = np.random.default_rng([int(seed), class_i])
        draws = [near[rng.choice(n_all, n_class, replace=False)].mean() if n_class and n_all >= n_class else np.nan
                 for _ in range(n_draws)] if n_class else []
        draws = [d for d in draws if d == d]
        baselines.append(baseline_row(frac, draws, sample=sample, condition=condition, metric='frac_near',
                                      against=f'random subsets of the {n_all} accepted boundaries, as many as the class',
                                      n=n_class, universe='accepted reference boundaries', classification=label))
    return rows, baselines


def run(ctx, inputs, params):
    positions_obj = one(inputs, 'positions')
    positions = read_table(positions_obj.path)[0]
    accepted = positions.loc[positions.accepted.astype(bool)].reset_index(drop=True)
    labels = params['class_labels'] or list(dict.fromkeys(accepted.classification))
    rows, baselines = [], []
    for transitions_obj in inputs['transitions']:
        transitions = match_chromosomes(accepted, read_table(transitions_obj.path)[0], positions_obj, transitions_obj)
        near = near_flags(accepted, transitions, params['transition_tolerance_bp'])
        r, b = class_rows(accepted, near, labels, params['transition_tolerance_bp'], params['random_draws'],
                          params['random_seed'], transitions_obj.facts.get('sample'), transitions_obj.facts.get('condition'))
        rows += r
        baselines += b
    facts = dict(parameters=params, positions=positions_obj.object_id, transitions=[o.object_id for o in inputs['transitions']],
                 rule='a boundary is near when an A/B transition of the same sample starts within transition_tolerance_bp of its start (inclusive)',
                 baseline='random subsets of the accepted reference boundaries, as many as the class; empirical p on each side (North et al. 2002)',
                 p_association='two-sided Fisher exact, class against the other accepted boundaries; boundaries taken as independent')
    where = 'result/boundary_class_transition/'
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    table = write_table(ctx, where + 'enrichment.parquet', pd.DataFrame(rows, columns=COLUMNS), facts, tsv=True)
    baseline = write_table(ctx, where + 'baseline.parquet',
                           pd.DataFrame(baselines, columns=['classification'] + BASELINE_COLUMNS), facts, tsv=True)
    return outputs({'enrichment': table, 'baseline': baseline}, facts={'enrichment': facts, 'baseline': facts},
                   stats={'n_rows': len(rows)})

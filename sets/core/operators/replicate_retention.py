"""Standard verb: within each condition, replicate against replicate — how many of one replicate's boundaries
the other replicate also calls, and how far their boundary counts differ.

For every ordered pair (A, B) of samples of the same condition: A's evaluable calls are the positions, and one
is retained in B when one of B's evaluable calls starts within match_tolerance_bins bins of it (inclusive) — the
rule set_retention applies to reference positions (interval_relations.match_counts > 0). The count difference is B's number
of evaluable calls relative to A's (n_b / n_a - 1), the per-pair form of set_retention's
relative_change_n_called_evaluable. These are the replicate-to-replicate numbers a condition's loss is read
against (e.g. the reference condition's two replicates).

With tolerance_sweep_bins, every pair is also matched at each of those tolerances: one block of rows per tolerance,
the main tolerance (match_tolerance_bins) first. Every row names its tolerance (tolerance_bp, an identity column the
verdict groups by; tolerance_bins) and whether it is the main one (main_tolerance), so one verdict is given per
tolerance and the card reads the main one first."""
from itertools import permutations

import numpy as np
import pandas as pd

from ._common import identity, match_chromosomes, outputs, read_table, with_identity, write_table
from .interval_relations import match_counts

COLUMNS = ['tolerance_bins', 'main_tolerance', 'condition', 'sample_a', 'sample_b', 'n_called_a', 'n_called_b',
           'n_called_raw_a', 'n_called_raw_b', 'n_retained_in_b', 'frac_retained_in_b',
           'relative_change_n_called', 'cutoff_a', 'cutoff_b', 'detector_a', 'detector_b']


def run(ctx, inputs, params):
    groups, calls, raw_counts, cutoffs, condition_of, detector = {}, {}, {}, {}, {}, {}
    for obj in inputs['calls']:
        sample = obj.facts['sample']
        groups.setdefault(obj.facts['condition'], []).append(sample)
        condition_of[sample] = obj.facts['condition']
        frame = read_table(obj.path)[0]
        raw_counts[sample] = len(frame)
        calls[sample] = frame.loc[frame.evaluable].reset_index(drop=True)
        cutoffs[sample] = obj.facts.get('derivation', {}).get('cutoff')
        # where the calls come from (called here, or the dataset's registered calls), as the card names each branch's
        detector[sample] = obj.facts.get('derivation', {}).get('detector')
    objects = {obj.facts['sample']: obj for obj in inputs['calls']}
    rows = []
    across = params['pairs'] == 'all'
    ordered = (list(permutations(list(calls), 2)) if across else
               [(a, b) for members in groups.values() for a, b in permutations(members, 2)])
    main = params['match_tolerance_bins']
    tolerances = list(dict.fromkeys([main] + list(params['tolerance_sweep_bins'] or [])))
    # one bin = the width of a call (every sample's calls are at the analysis resolution)
    width = next((int((c.end - c.start).iloc[0]) for c in calls.values() if len(c)), 0)
    for bins in tolerances:
        for a, b in ordered:
            condition = condition_of[b]
            own = calls[a]
            other = match_chromosomes(own, calls[b], objects[a], objects[b])
            hit = match_counts(own, other, bins * width) > 0
            rows.append(dict(tolerance_bp=bins * width, tolerance_bins=bins, main_tolerance=bins == main,
                             condition=condition, sample_a=a, sample_b=b, n_called_a=len(own), n_called_b=len(other),
                             n_called_raw_a=raw_counts[a], n_called_raw_b=raw_counts[b],
                             n_retained_in_b=int(hit.sum()), frac_retained_in_b=float(hit.mean()) if len(own) else np.nan,
                             relative_change_n_called=len(other) / len(own) - 1 if len(own) else np.nan,
                             cutoff_a=cutoffs[a], cutoff_b=cutoffs[b], detector_a=detector[a], detector_b=detector[b],
                             **({'condition_a': condition_of[a], 'condition_b': condition_of[b]} if across else {})))
    table = pd.DataFrame(rows, columns=['tolerance_bp'] + COLUMNS + (['condition_a', 'condition_b'] if across else []))
    ident = identity(params, window_bp=params['window'])
    facts = {'groups': groups, 'window': params['window'], 'match_tolerance_bins': main,
             'tolerance_sweep_bins': tolerances[1:]}
    key = (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else
           params['result_key'] + '/' if params['result_key'] else '')
    where = f"result/replicate_retention/w{params['window']}/" + key
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'pairs.parquet', with_identity(table, ident), facts, tsv=True)
    return outputs({'pairs': path}, facts={'pairs': facts}, stats={'n_pairs': len(table)})

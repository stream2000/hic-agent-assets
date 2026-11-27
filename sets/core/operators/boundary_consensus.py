"""Make one boundary set per condition and measure retention in both directions."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import (COORDS, _chromnames, align_chromosomes, data_chroms, evaluable_bins, identity, outputs, read_table,
                      select_window, write_table)
from .interval_relations import match_counts
from .random_positions import baseline_row, drawn_from, draws, universe

BOUNDARIES = COORDS + ['n_replicates_called']
PAIRS = ['condition_a', 'condition_b', 'n_replicates_a', 'n_replicates_b',
         'min_replicates_a', 'min_replicates_b', 'n_A', 'n_B',
         'matched_A_in_B', 'share_A_in_B', 'matched_B_in_A', 'share_B_in_A',
         'only_A', 'only_B', 'not_evaluable_A_in_B', 'not_evaluable_B_in_A',
         'only_A_partial', 'only_A_none', 'only_B_partial', 'only_B_none']
BASELINE = ['condition_from', 'condition_to', 'n', 'observed', 'random_mean', 'random_low', 'random_high',
            'n_draws', 'observed_quantile', 'fold_over_random', 'p_above_random', 'p_below_random', 'p_floor', 'universe']


def consensus(members, minimum, width, tolerance):
    calls = pd.concat(members, names=['sample', 'row']).reset_index(level='sample')
    # source: Dixon 2012 (PMID 22495300) reads the boundaries called in both replicates; a single replicate meets a minimum above 1 never, so its consensus is empty; n_replicates and min_replicates are printed in the pairs table [A654]
    if len(members) == 1:
        return calls[COORDS].assign(n_replicates_called=1) if minimum == 1 else calls.iloc[:0][COORDS].assign(
            n_replicates_called=pd.Series(dtype='int64'))
    rows = []
    for chrom, group in calls.groupby('chrom', sort=True, observed=True):
        group = group.sort_values('start')
        starts = group.start.to_numpy()
        i = 0
        while i < len(group):
            j = int(np.searchsorted(starts, starts[i] + tolerance, side='right'))
            cluster = group.iloc[i:j]
            count = cluster['sample'].nunique()
            if count >= minimum:
                start = int(np.median(starts[i:j]) // width) * width
                rows.append((chrom, start, min(start + width, int(cluster.end.max())), count))
            i = j
    return pd.DataFrame(rows, columns=BOUNDARIES)


def compare(a, b, tolerance):
    # library choice [A257]
    matched = int((match_counts(a, b, tolerance) > 0).sum())
    return matched, matched / len(a) if len(a) else np.nan


def condition_support(ctx, tracks, groups, required, params, grid, lengths):
    """Bins evaluable in enough selected replicate tracks to support a consensus call."""
    by_sample = {(t.facts['condition'], t.facts['sample']): t for t in tracks}
    support = {}
    for condition, members in groups.items():
        bins = []
        for sample in members:
            track = by_sample[condition, sample]
            frame, _ = read_table(track.path)
            window = select_window(track, params, frame)
            valid = evaluable_bins(ctx, track, frame, window, params['support_fraction'])
            aligned = align_chromosomes(grid, frame.loc[valid, COORDS], lengths, data_chroms(track))
            bins.append(aligned.drop_duplicates())
        counts = pd.concat(bins).groupby(COORDS, observed=True, sort=False).size()
        support[condition] = counts[counts >= required[condition]].reset_index()[COORDS]
    return support


def classify(source, target, target_support, tolerance, target_calls):
    """Matched, condition-only and unevaluable counts of the source calls, and the condition-only calls split by their support
    among the individual replicate calls of the target (same tolerance): some replicate matches (partial) or none does."""
    # library choice [A255]
    matched = match_counts(source, target, tolerance) > 0
    evaluable = match_counts(source, target_support, 0) > 0
    only = ~matched & evaluable
    supported = match_counts(source, target_calls, tolerance) > 0
    return (int(matched.sum()), int(only.sum()), int((~matched & ~evaluable).sum()),
            int((only & supported).sum()), int((only & ~supported).sum()))


def replicate_calls(members):
    """Every evaluable call of every replicate of a condition (one row per distinct position)."""
    return pd.concat(list(members.values()), ignore_index=True).drop_duplicates() if members else pd.DataFrame(columns=COORDS)


def random_baseline(ctx, tracks, sets, pair_rows, params, tolerance, lengths):
    allowed, window = universe(ctx, tracks, params)
    aligned = {c: align_chromosomes(allowed, frame, data_chroms(tracks[0]), lengths) for c, frame in sets.items()}
    simulated = {c: draws(allowed, frame, params['random_draws'], params['random_seed'])
                 for c, frame in aligned.items()}
    label = drawn_from({'derivation': {'universe': tracks, 'window': window,
                                       'support_fraction': params['support_fraction']}})
    rows = []
    for pair in pair_rows:
        a, b = pair['condition_a'], pair['condition_b']
        for source, target, share, size in [
            (a, b, pair['share_A_in_B'], pair['n_A']),
            (b, a, pair['share_B_in_A'], pair['n_B']),
        ]:
            indices = simulated[source]
            values = [compare(allowed.iloc[idx], aligned[target], tolerance)[1]
                      for idx in indices] if indices.shape[1] else []
            row = baseline_row(share, values, condition_from=source, condition_to=target, n=size, universe=label)
            if not values:
                row.update(p_above_random=np.nan, p_below_random=np.nan)
            rows.append(row)
    return rows


def run(ctx, inputs, params):
    width = params['bin_size']
    tolerance = params['match_tolerance_bins'] * width
    calls = []
    for obj in inputs['calls']:
        ref = obj.facts.get('reference') or {}
        known = {} if ref.get('lengths') == 'lower_bound' else data_chroms(obj) or {}
        calls.append((obj, read_table(obj.path)[0], known))
    lengths = {}
    for _, frame, known in calls:
        names = {c: known.get(c) for c in frame.chrom.astype(str).unique()}
        mapping = _chromnames.rename(names, lengths, names)
        for chrom, length in names.items():
            lengths.setdefault(mapping.get(chrom, chrom), length)
    grid = pd.DataFrame({'chrom': list(lengths)})
    groups = {}
    for obj, frame, known in calls:
        sites = align_chromosomes(grid, frame.loc[frame.evaluable, COORDS], lengths, known)
        groups.setdefault(obj.facts['condition'], {})[obj.facts['sample']] = sites.drop_duplicates().reset_index(drop=True)
    required, sets = {}, {}
    for condition, members in groups.items():
        rule = params['min_replicates']
        minimum = len(members) if rule == 'all' else len(members) // 2 + 1 if rule == 'majority' else int(rule)
        required[condition] = minimum
        sets[condition] = consensus(members, minimum, width, tolerance)
    reference = params['reference_condition']
    conditions = sorted(sets, key=lambda condition: (condition != reference, condition))
    tracks = inputs['tracks']
    support = condition_support(ctx, tracks, groups, required, params, grid, lengths)
    pairs = []
    for a, b in combinations(conditions, 2):
        set_a, set_b = sets[a], sets[b]
        hit_a, only_a, unavailable_a, partial_a, none_a = classify(set_a, set_b, support[b], tolerance, replicate_calls(groups[b]))
        hit_b, only_b, unavailable_b, partial_b, none_b = classify(set_b, set_a, support[a], tolerance, replicate_calls(groups[a]))
        share_a = hit_a / len(set_a) if len(set_a) else np.nan
        share_b = hit_b / len(set_b) if len(set_b) else np.nan
        pairs.append(dict(condition_a=a, condition_b=b, n_replicates_a=len(groups[a]), n_replicates_b=len(groups[b]),
                          min_replicates_a=required[a], min_replicates_b=required[b], n_A=len(set_a), n_B=len(set_b),
                          matched_A_in_B=hit_a, share_A_in_B=share_a, matched_B_in_A=hit_b, share_B_in_A=share_b,
                          only_A=only_a, only_B=only_b, not_evaluable_A_in_B=unavailable_a,
                          not_evaluable_B_in_A=unavailable_b, only_A_partial=partial_a, only_A_none=none_a,
                          only_B_partial=partial_b, only_B_none=none_b))
    use_baseline = bool(params['random_baseline'])
    baseline = random_baseline(ctx, tracks, sets, pairs, params, tolerance, lengths) if use_baseline else []
    boundaries = pd.concat([sets[c].assign(condition=c) for c in conditions], ignore_index=True)
    summary = pd.DataFrame(pairs, columns=PAIRS)
    random = pd.DataFrame(baseline, columns=BASELINE)
    window = params['window']
    folder = f'result/boundary_consensus/w{window}'
    # The calls are the input's: boundary_caller only names them. A caller other than insulation (the Dixon DI-HMM ones) writes
    # tables of its own beside the insulation tables (dihmm_boundaries.tsv, dihmm_pairs.tsv, dihmm_random.tsv) and a column naming
    # the caller.
    caller = params.get('boundary_caller') or 'insulation'
    prefix = '' if caller == 'insulation' else f'{caller}_'
    tables = {'boundaries': boundaries, 'pairs': summary, 'random': random}
    scope = identity({'depth_seed': params.get('depth_seed')}, window_bp=window,
                     tolerance_bins=params['match_tolerance_bins'])
    paths = {}
    for name, frame in tables.items():
        # The engine expects a file for every operator port. Keep the disabled baseline outside delivery.
        enabled = name != 'random' or use_baseline
        path = f'{folder}/{prefix}{name}.parquet' if enabled else 'random_disabled.parquet'
        frame = frame.assign(**scope)
        if prefix:
            frame = frame.assign(boundary_caller=caller)
        paths[name] = write_table(ctx, path, frame, tsv=enabled)
    reference = inputs['calls'][0].facts.get('reference')
    return outputs(paths, facts={'boundaries': {'reference': reference}} if reference is not None else {})

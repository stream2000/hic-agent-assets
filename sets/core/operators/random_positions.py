"""Standard verb: random positions as a chance baseline for an interval set.

For each draw, place as many bins on each chromosome as the input set has on the evaluable
bins there, uniformly without replacement among those evaluable bins (call_boundaries rule;
with several tracks a bin must be evaluable in every one, as contrast's joint mask; same as
regioneR randomizeRegions(per.chromosome=TRUE) with the non-evaluable bins masked, or
bedtools shuffle -chrom -incl -noOverlapping on the bin grid). Output is a boundary_set
with every draw stacked and a `draw` column, so the verbs that score a set (contrast's
retention match, boundary_peak_overlap) score each draw with their own code."""
import numpy as np
import pandas as pd

from ._common import (COORDS, align_chromosomes, data_chroms, match_chromosomes, evaluable_bins, one, outputs, read_table,
                      require_bin_matches, select_window, write_table)

QUANTILES = (0.025, 0.975)
BASELINE_COLUMNS = ['condition', 'sample', 'metric', 'against', 'observed', 'n',
                    'random_mean', 'random_low', 'random_high', 'n_draws',
                    'observed_quantile', 'fold_over_random', 'p_above_random', 'p_below_random', 'p_floor', 'universe']


def drawn_from(facts):
    """Where the random positions were drawn from, in words (the baseline tables' universe column)."""
    d = facts['derivation']
    return (f"bins evaluable in all {len(d['universe'])} insulation tracks (window {d['window']} bp, "
            f"support_fraction {d['support_fraction']}); per draw, on each chromosome as many bins as the "
            f"input set has on evaluable bins there, uniform without replacement")


def baseline_row(observed, draws, **labels):
    """Observed value against the per-draw values: mean, central 95% range, where it falls, the fold over the
    random mean, and one-sided empirical p on each side (North et al. 2002):
    p_above_random = (1 + #draws >= observed) / (1 + n_draws), p_below_random = (1 + #draws <= observed) / (1 + n_draws).
    Neither side is assumed; a two-sided p is 2 x the smaller (capped at 1)."""
    draws = np.asarray(draws, float)
    low, high = np.quantile(draws, QUANTILES) if len(draws) else (np.nan, np.nan)
    mean = float(draws.mean()) if len(draws) else np.nan
    return dict(labels, observed=observed, random_mean=mean,
                random_low=float(low), random_high=float(high), n_draws=len(draws),
                observed_quantile=float((draws < observed).mean()) if len(draws) else np.nan,
                fold_over_random=float(observed / mean) if mean else np.nan,
                p_floor=1 / (1 + len(draws)) if len(draws) else np.nan,
                p_above_random=float((1 + (draws >= observed).sum()) / (1 + len(draws))),
                p_below_random=float((1 + (draws <= observed).sum()) / (1 + len(draws))))


def baseline_table(rows):
    return pd.DataFrame(rows, columns=BASELINE_COLUMNS)


def universe(ctx, tracks, params):
    """Bins evaluable in every track (contrast's joint mask), and the window that defined them."""
    allowed = None
    for track in tracks:
        frame = read_table(track.path)[0]
        window = select_window(track, params, frame)
        own = frame.loc[evaluable_bins(ctx, track, frame, window, params['support_fraction']), COORDS]
        if allowed is None:
            allowed = own
        else:
            own = match_chromosomes(allowed, own, tracks[0], track)
            allowed = allowed.merge(own, on=COORDS)
    return allowed.reset_index(drop=True), window


def draws(allowed, source, n_draws, seed):
    """Row numbers into allowed, one row per draw: on each chromosome as many bins as source has
    there among the allowed bins, uniformly without replacement within a draw."""
    counts = source[COORDS].merge(allowed, on=COORDS).chrom.value_counts()
    rng = np.random.default_rng(seed)
    picks = []
    for chrom in sorted(counts.index):
        rows = np.flatnonzero(allowed.chrom.eq(chrom).to_numpy())
        k = int(counts[chrom])
        if k > len(rows):
            raise ValueError(f'random_positions: {chrom} has {k} intervals but only {len(rows)} evaluable bins')
        picks.append(rows[np.stack([rng.choice(len(rows), k, replace=False) for _ in range(n_draws)])])
    return np.concatenate(picks, axis=1) if picks else np.empty((n_draws, 0), int)


def track_values(tracks, positions, window):
    """Each track's log2 insulation at the given positions (row order kept; missing = NaN), by sample."""
    column = f'log2_insulation_score_{window}'
    result = {}
    grid = positions[COORDS].astype({'chrom': str})
    for track in tracks:
        source = read_table(track.path)[0][COORDS + [column]]
        aligned = align_chromosomes(grid, source, track_lengths=data_chroms(track))
        rows = grid.merge(aligned, on=COORDS, how='left', indicator=True)
        require_bin_matches(grid, source, rows._merge.eq('both').any(), f"track {track.object_id}")
        result[track.facts['sample']] = rows[column].to_numpy(float)
    return result


def run(ctx, inputs, params):
    intervals = one(inputs, 'intervals')
    allowed, window = universe(ctx, inputs['track'], params)
    source = match_chromosomes(allowed, read_table(intervals.path)[0], inputs['track'][0], intervals)
    picks = draws(allowed, source, params['n_draws'], params['seed'])
    table = allowed.iloc[picks.ravel()].reset_index(drop=True)
    table['draw'] = np.repeat(np.arange(params['n_draws']), picks.shape[1])
    table = table.sort_values(['draw', 'chrom', 'start'], kind='stable').reset_index(drop=True)
    table['strength'], table['evaluable'] = np.nan, True
    table = table[COORDS + ['strength', 'evaluable', 'draw']]
    facts = {'sample': intervals.facts.get('sample'), 'condition': intervals.facts.get('condition'),
             'called_on': intervals.facts.get('called_on'),
             'derivation': {'method': 'random_positions', 'window': window, 'source_set': intervals.object_id,
                            'universe': [t.object_id for t in inputs['track']], 'n_draws': params['n_draws'],
                            'seed': params['seed'], 'support_fraction': params['support_fraction'], 'external': False}}
    path = write_table(ctx, 'positions.parquet', table, facts)
    # The candidate bins themselves, in draw order (the rows draws() indexes), so a verb can place its own
    # matched random sets in the same universe (group_rates).
    candidates = allowed.assign(strength=np.nan, evaluable=True)[COORDS + ['strength', 'evaluable']]
    universe_facts = dict(facts, derivation=dict(facts['derivation'], method='random_positions candidate bins'))
    return outputs({'positions': path, 'universe': write_table(ctx, 'universe.parquet', candidates, universe_facts)},
                   facts={'positions': facts, 'universe': universe_facts},
                   stats={'n_per_draw': int(picks.shape[1]), 'n_draws': params['n_draws'],
                          'n_evaluable_bins': len(allowed),
                          **({'effective_params': {'window': window}} if params['window'] != window else {})})

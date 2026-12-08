"""boundary_retention: for every ordered pair of samples (A, B), the share of A's evaluable boundary calls that B also
calls within the tolerance, beside the share expected when A's calls are moved at random (circular shift).

Inputs: tracks ([{label, path, group}] insulation_track tables, one window and resolution); optional calls (the same
samples' calls of another registered caller, e.g. dihmm_domains; read by _boundary_calls, placed on the tracks' bin
grid, every call evaluable), compared the same way beside the insulation calls (one block of rows per caller). A domain
caller's gaps are regions: two are within the tolerance when the space between them is (_boundary.match_counts), in
the match and in the circular-shift null alike.
Params: tolerance_bins, null_draws, null_seed, calls_rule, max_gap_bp, caller_name.

Outputs: pairs.tsv (one row per caller and ordered pair: caller, sample_a, sample_b, condition_a, condition_b, kind (within_condition |
across_condition), n_called_a, n_called_b, n_retained_in_b, frac_retained_in_b, tolerance_bins, and the null columns
null_mean, null_low, null_high, fold_over_null, p_above_null, p_floor) and matched.tsv (A's calls with their match in
each B). Pair values only: hicrun.compare does not test a pair table."""
import itertools

import numpy as np
import pandas as pd

from _boundary import calls, chrom_sizes, circular_shift, match_counts, read_tracks, start_within
from _boundary_calls import caller_of, check_window, entries, on_grid, read_calls
from _hic import Timer, part_of, read_job, split_parts, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    check_window(p, window, size, 'boundary_retention')
    tol = int(p['tolerance_bins']) * size
    callers = {'insulation': {s: calls(t) for s, t in tracks.items()}}
    notes = []
    if job['inputs'].get('calls'):
        paths = entries(job['inputs']['calls'])
        missing = [s for s in tracks if s not in paths]
        if missing:
            raise ValueError(f'calls has no table for {missing} (has {sorted(paths)}); give the tracks\' samples')
        name = p.get('caller_name') or caller_of(next(iter(paths.values()))) or 'calls'
        name = 'calls' if name == 'insulation' else name
        chroms = sorted({str(c) for t in tracks.values() for c in t.chrom.unique()})
        callers[name] = {}
        for s in tracks:
            pos, how = read_calls(paths[s], p['calls_rule'], p['max_gap_bp'])
            callers[name][s], dropped = on_grid(pos, size, chroms)
            if dropped:
                notes.append(f'{name} {s}: {dropped} calls on chromosomes the tracks do not cover left out')
        notes.append(f'{name}: {how}; placed on the tracks\' {size} bp bins, every call evaluable')
    sizes = chrom_sizes(tracks)
    rows, matched = [], []
    for caller, sets in callers.items():
        for a, b in itertools.permutations(tracks, 2):
            x, y = sets[a], sets[b]
            hit = match_counts(x, y, tol) > 0
            row = {'caller': caller, 'sample_a': a, 'sample_b': b, 'condition_a': groups[a], 'condition_b': groups[b],
                   'kind': 'within_condition' if groups[a] == groups[b] else 'across_condition', 'window_bp': window,
                   'tolerance_bins': int(p['tolerance_bins']), 'n_called_a': len(x), 'n_called_b': len(y),
                   'n_retained_in_b': int(hit.sum()), 'frac_retained_in_b': float(hit.mean()) if len(x) else np.nan}
            if int(p['null_draws']) > 0 and len(x):
                null = circular_shift(x.assign(end=x.start + size), sizes, start_within(y, tol), B=int(p['null_draws']),
                                      seed=int(p['null_seed']))
                row.update(null_mean=null['null_mean'], null_low=null['null_low'], null_high=null['null_high'],
                           fold_over_null=null['fold'], p_above_null=null['p_above'], p_floor=null['p_floor'],
                           null_draws=null['B'], null_seed=null['seed'])
            rows.append(row)
            matched.append(x.assign(caller=caller, sample_a=a, sample_b=b, retained=hit))
    pd.DataFrame(rows).to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.17g')
    matched = pd.concat(matched, ignore_index=True)
    matched.to_csv(out / 'matched.tsv', sep='\t', index=False)
    tables = {'pairs': out / 'pairs.tsv', 'matched': out / 'matched.tsv'}
    parts = split_parts(dict.fromkeys(c for t in tracks.values() for c in t.chrom.astype(str)))
    if parts:           # the share per chromosome part (the autosomes and X apart), from the matched calls
        m = matched.assign(part=part_of(matched.chrom.astype(str), parts))
        got = m.groupby(['caller', 'sample_a', 'sample_b', 'part'], sort=False).retained.agg(['size', 'sum'])
        part_rows = [{'caller': r['caller'], 'sample_a': r['sample_a'], 'sample_b': r['sample_b'],
                      'condition_a': r['condition_a'], 'condition_b': r['condition_b'], 'kind': r['kind'], 'part': name,
                      'chroms': ', '.join(members), 'n_called_a': int(n), 'n_retained_in_b': int(k),
                      'frac_retained_in_b': k / n if n else np.nan}
                     for r in rows for name, members in parts.items()
                     for n, k in [tuple(got.loc[(r['caller'], r['sample_a'], r['sample_b'], name)])
                                  if (r['caller'], r['sample_a'], r['sample_b'], name) in got.index else (0, 0)]]
        pd.DataFrame(part_rows).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    facts = {'window_bp': window, 'bin_size': size, 'tolerance_bp': tol, 'samples': list(tracks),
             'seconds': timer.seconds(),
             'definition': 'n_retained_in_b: evaluable calls of A with an evaluable call of B whose start lies within '
                           f'{tol} bp (inclusive; a domain caller\'s gap regions: the space between the two regions); '
                           'denominator: A\'s evaluable calls. Null: A\'s calls moved along each '
                           'chromosome by one random offset (circular shift, regioneR), the same share counted; '
                           'p_above_null = (1 + draws >= observed) / (1 + draws)'}
    notes += [f'{caller} {s}: no evaluable boundary calls' for caller, sets in callers.items() for s, c in sets.items()
              if not len(c)]
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

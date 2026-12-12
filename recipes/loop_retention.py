"""loop_retention: per sample, how many loops of one fixed set its own calls contain, and how many of its calls are
not in the set.

Inputs: calls (loop_calls: [{label, path, group}] or {name: BEDPE}); loops (the fixed set: a BEDPE, or reference_loops).
Params: match_tolerance_bp, length_classes.

A fixed loop is retained in a sample when one of the sample's calls matches it (_loops.loop_pairs: the same
chromosomes, both ends of the left anchors within the sum of the two left-anchor widths and both ends of the right
anchors within the sum of the two right-anchor widths; 10 kb for 5 kb calls, Juicer CompareLists; or
match_tolerance_bp at all four ends). frac_retained = retained / fixed loops; n_new = the sample's
calls that match no fixed loop, frac_new = n_new / its calls; the other direction beside frac_retained:
frac_calls_in_fixed = the share of the sample's calls that match a fixed loop (1 - frac_new), so a set made from one
condition's calls is read both ways (a deeper map calls more, which lowers frac_calls_in_fixed and raises
frac_retained). By length: the fixed loops cut into length_classes
equal-count classes by the quantiles of their length; the calls are put in the same
classes by the same cut points. Outputs: summary.tsv (one row per sample), by_length.tsv, status.tsv (per fixed loop and
sample: retained).

The set read against itself: when the fixed set is one sample's calls, every row of another condition carries the
same shares read on the other samples of the set's condition (*_same_condition: their mean, with the lowest and
highest as _low/_high): the re-call where nothing changed, the floor a share across conditions is read against. The
set's sample is the one its table came from (job field sources: a table of a loop_calls job names that job's label),
else the one sample whose calls are the same loops (none when several are). Its own row is left empty where it reads
that very table (it retains every loop by construction); where its calls were made again (an equal-depth draw of the
same map) its row stays, the same map drawn and called again. Where the set's condition has no other sample (calls
pooled per condition, or one map), or the set's calls carry no condition (a {name: path} entry that is no registered
sample; a registered sample's name gives its condition, job field input_groups), the floor is empty and
*_same_condition_why_empty says why."""
import os

import numpy as np
import pandas as pd

from _hic import Timer, align_chroms, read_job, write_result
from _loops import (BEDPE, feature_ids, loop_inputs, loop_length, match_choice, match_options, match_text, matched_mask,
                    read_calls)


def classes_of(lengths, edges, k):
    """Class 1..k of each length: equal-count classes at the fixed set's length quantiles, left-closed, the outer
    classes open."""
    return np.clip(np.searchsorted(edges[1:-1], lengths, side='right'), 0, k - 1) + 1


FLOORED = ('frac_retained', 'frac_new')     # the shares read against the set's condition among themselves


def same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a == b


def set_source(job, sets, fixed):
    """(label, its own table) of the sample whose calls the fixed set is: the label its table names (sources), else
    the one set whose loops are the set's (several alike: none, which one selected them is not known); None."""
    named = ((job.get('sources') or {}).get('loops') or {}).get('label')
    paths = {label: str(path) for label, _, path in loop_inputs(job, 'calls')}
    if named in paths:
        return named, same_file(paths[named], str(job['inputs']['loops']))
    key = lambda f: set(map(tuple, f[BEDPE].astype(str).to_numpy()))
    want = key(fixed)
    alike = [label for label, _, calls in sets
             if key(calls.loc[calls.chrom1.eq(calls.chrom2), BEDPE].drop_duplicates()) == want]
    return (alike[0], True) if len(alike) == 1 else None


def same_condition(rows, sets, source, unnamed):
    """The set read against itself: on each row of another condition than the set's sample's (`source`: its label and
    whether its row reads the set's own table) the floor of FLOORED, the same share on the other samples of that
    condition (mean, lowest, highest), or why there is none; the sample's row emptied where it reads the set's own
    table. `unnamed`: the labels whose condition the calls do not give (a {name: path} entry that is no registered
    sample)."""
    label, own = source
    group = next(g for l, g, _ in sets if l == label)
    named = label in unnamed
    peers = [r for r in rows if r['condition'] == group and r['sample'] != label] if not named else []
    why = (f'{label} names no registered sample, so its condition is not known; calls= keyed by sample names, or the '
           'loop_calls result, gives it' if named else
           f'{label} is the only {group} call set (calls pooled per condition, or one map: pool= merges the libraries '
           'whose calls set against each other give this floor; loop_calls without pool calls each library)')
    for r in rows:
        r['set_condition'] = group if not named else 'the set\'s condition'
        if r['sample'] == label:
            if own:
                for c in ('frac_retained', 'frac_calls_in_fixed', 'frac_new'):
                    r[c] = np.nan
            continue
        if not named and r['condition'] == group:
            continue
        for c in FLOORED:
            vals = [p[c] for p in peers if np.isfinite(p[c])]
            if vals:
                r[f'{c}_same_condition'] = float(np.mean(vals))
                if len(vals) > 1:
                    r[f'{c}_same_condition_low'], r[f'{c}_same_condition_high'] = float(min(vals)), float(max(vals))
            else:
                r[f'{c}_same_condition_why_empty'] = why


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    fixed = read_calls(job['inputs']['loops'])
    fixed = fixed.loc[fixed.chrom1.eq(fixed.chrom2), BEDPE].drop_duplicates().reset_index(drop=True)
    if not len(fixed):
        raise ValueError('the fixed loop set has no intrachromosomal loop')
    sets = [(label, group, read_calls(path)) for label, group, path in loop_inputs(job, 'calls')]
    sets = [(label, group, align_chroms(calls, fixed.chrom1.unique(), (label, 'fixed loops'),
                                        columns=('chrom1', 'chrom2'))) for label, group, calls in sets]
    widths = sorted({int(w) for f in [fixed] + [f for _, _, f in sets]
                     for w in pd.concat([f.end1 - f.start1, f.end2 - f.start2]).unique()})
    tol = match_options(p.get('match_tolerance_bp'))
    k = int(p['length_classes'])
    fixed_len = loop_length(fixed)
    edges = np.quantile(fixed_len, np.linspace(0, 1, k + 1))
    fixed_class = classes_of(fixed_len, edges, k)
    rows, by_length, status = [], [], []
    for label, group, calls in sets:
        calls = calls.loc[calls.chrom1.eq(calls.chrom2), BEDPE].drop_duplicates().reset_index(drop=True)
        kept = matched_mask(fixed, calls, tol)
        new = ~matched_mask(calls, fixed, tol)
        n_calls = len(calls)
        rows.append(dict(sample=label, condition=group, n_fixed=len(fixed), n_retained=int(kept.sum()),
                         frac_retained=float(kept.mean()), n_calls=n_calls, n_calls_in_fixed=int((~new).sum()),
                         frac_calls_in_fixed=float((~new).mean()) if n_calls else np.nan, n_new=int(new.sum()),
                         frac_new=float(new.mean()) if n_calls else np.nan))
        call_class = classes_of(loop_length(calls), edges, k) if n_calls else np.array([], int)
        for c in range(1, k + 1):
            lo, hi = float(edges[c - 1]), float(edges[c])
            in_fixed, in_calls = fixed_class == c, call_class == c
            by_length.append(dict(sample=label, condition=group, length_class=c, low_bp=lo, high_bp=hi,
                                  n_fixed=int(in_fixed.sum()), n_retained=int(kept[in_fixed].sum()),
                                  frac_retained=float(kept[in_fixed].mean()) if in_fixed.any() else np.nan,
                                  n_calls=int(in_calls.sum()), n_calls_in_fixed=int((~new[in_calls]).sum()),
                                  frac_calls_in_fixed=float((~new[in_calls]).mean()) if in_calls.any() else np.nan,
                                  n_new=int(new[in_calls].sum()),
                                  frac_new=float(new[in_calls].mean()) if in_calls.any() else np.nan))
        status.append(fixed.assign(sample=label, condition=group, retained=kept))
    spec, groups = job['inputs']['calls'], (job.get('input_groups') or {}).get('calls') or {}
    source = set_source(job, sets, fixed)
    if source is not None:
        same_condition(rows, sets, source, set(spec) - set(groups) if isinstance(spec, dict) else set())
    pd.DataFrame(rows).to_csv(out / 'summary.tsv', sep='\t', index=False)
    pd.DataFrame(by_length).to_csv(out / 'by_length.tsv', sep='\t', index=False)
    st = pd.concat(status, ignore_index=True)
    st.insert(6, 'feature_id', feature_ids(st))
    st.to_csv(out / 'status.tsv', sep='\t', index=False)
    facts = {'match': {'tolerance_bp': tol, 'rule': match_text(tol)},
             'anchor_widths_bp': widths, 'n_fixed': int(len(fixed)), 'length_edges_bp': [float(x) for x in edges],
             'seconds': timer.seconds()}
    if tol is None:
        facts['choices'] = {'match_tolerance_bp': match_choice(widths, len(sets) + 1)}
    notes = []
    if source is not None:
        facts['set_from'] = source[0]
        notes.append(f'the fixed set is {source[0]}\'s own calls: its row is left empty (it calls every loop of the '
                     'set by construction)' if source[1] else
                     f'the fixed set is {source[0]}\'s calls; its row reads its map drawn again and called again')
    for r in rows:
        if r['n_calls'] == 0:
            notes.append(f'{r["sample"]} has no calls: frac_retained 0, frac_new missing')
    write_result(job, tables={'summary': out / 'summary.tsv', 'by_length': out / 'by_length.tsv',
                              'status': out / 'status.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

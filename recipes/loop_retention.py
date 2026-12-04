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
sample: retained)."""
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _loops import (BEDPE, feature_ids, loop_inputs, loop_length, match_choice, match_options, match_text, matched_mask,
                    read_calls)


def classes_of(lengths, edges, k):
    """Class 1..k of each length: equal-count classes at the fixed set's length quantiles, left-closed, the outer
    classes open."""
    return np.clip(np.searchsorted(edges[1:-1], lengths, side='right'), 0, k - 1) + 1


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    fixed = read_calls(job['inputs']['loops'])
    fixed = fixed.loc[fixed.chrom1.eq(fixed.chrom2), BEDPE].drop_duplicates().reset_index(drop=True)
    if not len(fixed):
        raise ValueError('the fixed loop set has no intrachromosomal loop')
    sets = [(label, group, read_calls(path)) for label, group, path in loop_inputs(job['inputs']['calls'])]
    widths = sorted({int(w) for f in [fixed] + [f for _, _, f in sets]
                     for w in pd.concat([f.end1 - f.start1, f.end2 - f.start2]).unique()})
    tol = match_options(None if p.get('match_tolerance_bp') in (None, 'auto') else p['match_tolerance_bp'])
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
    for r in rows:
        if r['n_calls'] == 0:
            notes.append(f'{r["sample"]} has no calls: frac_retained 0, frac_new missing')
    write_result(job, tables={'summary': out / 'summary.tsv', 'by_length': out / 'by_length.tsv',
                              'status': out / 'status.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

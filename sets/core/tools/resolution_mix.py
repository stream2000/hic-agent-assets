"""First-screen line for the measures read from each sample's own loop calls (count, length, retention, new loops): the
resolution mix of the calls, and whether it differs between conditions beyond replicate variation.

Why (the Nakato 2023 time course, 2026-11-16): the registered loop calls of the samples merge Juicer HiCCUPS calls of 5, 10 and 25 kb;
the shares differ between samples (25 kb: 33% in one control, 84% at 72 h) and a count or median length of such a list reads
the mix as well as the loops. An answer said "loops almost all disappear" from the count while the strength at fixed positions
was still 43% of the control's. The mix was on the page only as one sentence of the reference loops card.

Registry (measures/*.yaml) `resolution_mix: {table}`: loop_pair_retention/resolution.tsv (sample, condition, resolution_bp,
n_loops, share, loop_length_median_bp). cards.py puts lines(m, items, root) under the numbers on both layers.

No threshold: the mix differs between conditions "beyond replicate variation" when the largest between-condition difference of
a resolution's mean share is larger than the largest difference between replicates of one condition (the rule of the verdicts);
without replicates the shares are given and the replicate variation is said to be unseen."""
import csv
from collections import defaultdict
from pathlib import Path


def _rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _kb(bp):
    return f'{bp / 1000:g} kb'


def _pct(x):
    return f'{100 * x:.0f}%'


def _pts(x):
    return f'{100 * x:.0f} percentage points'


def lines(m, items, root):
    """The card lines, or [] (no registry `resolution_mix`, table not delivered, or the calls are of one resolution)."""
    spec = m.get('resolution_mix')
    item = next((i for i in items if spec and i['table'].endswith(spec['table'])), None)
    if not item or not (Path(root) / item['path']).is_file():
        return []
    rows = [r for r in _rows(Path(root) / item['path']) if r.get('branch', 'main') in ('', 'main')]
    sizes = sorted({int(float(r['resolution_bp'])) for r in rows})
    if len(sizes) < 2:
        return []
    share = defaultdict(dict)   # sample -> resolution -> share
    condition = {}
    for r in rows:
        share[r['sample']][int(float(r['resolution_bp']))] = float(r['share'])
        condition[r['sample']] = r['condition']
    by_condition = defaultdict(list)
    for s, c in condition.items():
        by_condition[c].append(s)
    mean = {c: {w: sum(share[s].get(w, 0.0) for s in ss) / len(ss) for w in sizes} for c, ss in by_condition.items()}
    pieces = [f"{c}{f' ({len(ss)} samples)' if len(ss) > 1 else ''} " + ' / '.join(f'{_kb(w)} {_pct(mean[c][w])}' for w in sizes)
              for c, ss in by_condition.items()]
    # the resolution whose mean share differs most between two conditions, and the replicates' own largest difference
    best = max(((abs(mean[a][w] - mean[b][w]), w, a, b) for w in sizes for a in mean for b in mean if a < b),
               default=(0.0, sizes[0], '', ''))
    within = max((abs(share[a].get(w, 0.0) - share[b].get(w, 0.0)) for w in sizes
                  for ss in by_condition.values() for a in ss for b in ss if a < b), default=None)
    first = 'Resolution mix of the loop calls: ' + '; '.join(pieces)
    if len(by_condition) < 2:
        return [first + ' (one condition)']
    diff, w, a, b = best
    low, high = sorted((a, b), key=lambda c: mean[c][w])
    span = f'the {_kb(w)} share goes from {_pct(mean[low][w])} ({low}) to {_pct(mean[high][w])} ({high})'
    if within is None:
        second = (f"Between conditions {span}; no condition has replicates, so the variation of the mix between replicates is not seen. "
                  'A loop count or length of these lists reads the mix as well as the loops')
    elif diff > within:
        second = (f"Between conditions {span}, more than replicates differ (largest {_pts(within)}): a difference of loop "
                  'count or length between these samples can come from the mix, not from a change of loops')
    else:
        second = (f"Between conditions the mix differs by at most {_pts(diff)} ({span}), within what replicates differ "
                  f'({_pts(within)})')
    third = ('Read count and length within one resolution (loop_pair_retention/resolution.tsv), and the change of loops from the '
             'strength at fixed positions (loop_strength)') if within is None or diff > within else ''
    return [f'Warning: {first}. {second}.' + (f' {third}.' if third else '')]

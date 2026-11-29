"""signal_by_class: 1D signals (histone marks, replication timing, lamin, ATAC ...) of the bins of each class.

Inputs: track (a table with chrom, start, end and track_column: the sample's E1 for classes=sign, or a class label
for classes=labels, for example subcompartment_states bins); signals (named files {name: bigWig or bedGraph}).
Each bin's value is the track's mean over the bases of the bin it covers (_signal.bin_means), as Rao et al. 2014
V.b.2 binned the signals into 100 kb bins (mean in each bin). Bins are the units.

classes=sign: A (track > 0) against B (< 0): n, mean and median of each, differences A - B, the two-sided
Mann-Whitney U and auc = U / (n_A n_B) (the old signal_by_compartment and its golden).
classes=labels: each class against all other labelled bins (Rao 2014 V.b.2): the class median over the median of all
labelled bins (estimate_kind ratio; a track with negative values or a median not above zero gets the difference of
the medians instead, estimate_kind difference), the Spearman rho of the signal with a +1 / -1 class indicator, and
the two-sided Mann-Whitney U of the class against the rest. q: Benjamini-Hochberg over every row of the table.
Spatial reading (_spatial.py, permutation=circular_shift): per row, p_perm = the rank-sum z against permutations
circular shifts of the class track along each chromosome (the signal stays on its bins), q_perm its BH q, and 95 %
intervals of median_difference and auc from resampling chromosome arms (bootstrap_blocks). Seeded by seed."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from _hic import Timer, read_job, write_result
from _tracks import bin_means, classes_of
from _stats import bh
from _spatial import Rotation, arm_blocks, class_reading, dense_grid, headline, method_flags, off_centre


def _one(args):
    name, path, bins = args
    values, cov, facts = bin_means(path, bins)
    return name, values, cov, facts


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['track_column']
    track = pd.read_csv(job['inputs']['track'], sep='\t')
    for c in ('chrom', 'start', 'end', col):
        if c not in track:
            raise ValueError(f'the track table has no {c!r} column (columns {list(track.columns)[:12]}); give '
                             'track_column=<the class or E1 column>')
    track = track.drop_duplicates(['chrom', 'start', 'end']).reset_index(drop=True)
    track['chrom'] = track.chrom.astype(str)
    mode = p['classes']
    track['class'] = classes_of(track, col, mode)
    signals = job['inputs']['signals']
    if isinstance(signals, str):
        signals = {'signal': signals}
    bins = track[['chrom', 'start', 'end']]
    nproc = max(1, min(int(job.get('nproc', 1)), len(signals)))
    tasks = [(n, path, bins) for n, path in signals.items()]
    if nproc > 1:
        with ProcessPoolExecutor(nproc) as pool:
            results = list(pool.map(_one, tasks))
    else:
        results = [_one(t) for t in tasks]
    wide = track[['chrom', 'start', 'end', 'class']].copy()
    track_facts = {}
    rows = []
    cls = wide['class']
    labelled = cls.notna().to_numpy()
    for name, values, cov, facts in results:
        wide[name] = values
        track_facts[name] = facts
        fin = np.isfinite(values)
        if mode == 'sign':
            a, b = values[(cls == 'A').to_numpy() & fin], values[(cls == 'B').to_numpy() & fin]
            row = {'signal': name, 'class_a': 'A', 'class_b': 'B', 'n_a': len(a), 'n_b': len(b)}
            if len(a) and len(b):
                u = stats.mannwhitneyu(a, b, alternative='two-sided')
                row.update(mean_a=a.mean(), mean_b=b.mean(), median_a=np.median(a), median_b=np.median(b),
                           median_difference=np.median(a) - np.median(b), mean_difference=a.mean() - b.mean(),
                           # the measure's main reading in either mode: under sign the A-against-B difference
                           estimate=np.median(a) - np.median(b), estimate_kind='difference A - B',
                           U=float(u.statistic), p=float(u.pvalue), auc=float(u.statistic) / (len(a) * len(b)))
            rows.append(row)
            continue
        base = values[labelled & fin]
        median_all = float(np.median(base)) if len(base) else np.nan
        signed = bool(len(base) and (base.min() < 0 or not median_all > 0))
        for label in sorted(cls.dropna().unique(), key=str):
            member = (cls == label).to_numpy()
            a, b = values[member & fin], values[labelled & ~member & fin]
            row = {'signal': name, 'class_a': label, 'class_b': 'all other classes', 'n_a': len(a), 'n_b': len(b),
                   'median_all': median_all}
            if len(a) and len(b):
                ma = float(np.median(a))
                u = stats.mannwhitneyu(a, b, alternative='two-sided')
                ind = np.where(member[labelled & fin], 1.0, -1.0)
                rho = stats.spearmanr(values[labelled & fin], ind)[0]
                row.update(median_a=ma, median_b=float(np.median(b)), mean_a=a.mean(), mean_b=b.mean(),
                           estimate=(ma - median_all) if signed else ma / median_all,
                           estimate_kind='difference' if signed else 'ratio', spearman_rho=float(rho),
                           U=float(u.statistic), p=float(u.pvalue), auc=float(u.statistic) / (len(a) * len(b)))
            rows.append(row)
    notes = []
    spatial_facts = {}
    if p.get('permutation', 'circular_shift') != 'none' and rows:
        dense = dense_grid(track.chrom, track.start, track.end)
        if dense is not None:                   # rotate the genome's bin grid: bins absent from the table move too
            grid, row_of = dense
        else:
            order = np.lexsort((track.start.to_numpy(np.int64), track.chrom.to_numpy(str)))
            grid, row_of = track.iloc[order][['chrom', 'start', 'end']].reset_index(drop=True), np.argsort(order)
            notes.append('the class table has rows of uneven width: the shift moves whole rows (segments), not bp')
        rotation = Rotation(grid.chrom.astype(str), grid.start)
        labels = np.full(len(grid), None, dtype=object)
        labels[row_of] = cls.to_numpy(object)
        arms = (job.get('references') or {}).get('arms') if p.get('bootstrap_blocks', 'arms') == 'arms' else None
        block, _, kind = arm_blocks(track.chrom.astype(str), track.start.to_numpy(np.int64), arms, notes)
        draws, seed = int(p['permutations']), int(p['seed'])
        for row in rows:
            b = '__rest__' if row['class_b'] == 'all other classes' else row['class_b']
            row.update(class_reading(wide[row['signal']].to_numpy(float), row_of, labels, rotation, block,
                                     row['class_a'], b, draws=draws, seed=seed))
        notes.append(headline('class track rotated, signals fixed on their bins', draws, kind, unit='bins'))
        what = lambda r: f"{r['signal']} {r['class_a']} vs {r['class_b']}"
        notes.extend(off_centre(rows, what))
        spatial_facts = {'permutation': 'circular shift of the class track along each chromosome', 'bootstrap_blocks': kind,
                         'permutations': draws, 'seed': seed}
        flags = method_flags(rows, what)
        if flags:
            spatial_facts['method_flags'] = flags
    else:
        notes.append('permutation=none: no circular-shift p or block interval; p counts bins as independent')
    tests = pd.DataFrame(rows)
    if 'p' in tests:
        tests['q'] = bh(tests['p'].to_numpy(float))['q']
    if 'p_perm' in tests:
        tests['q_perm'] = bh(tests['p_perm'].to_numpy(float))['q']
    tests.to_csv(out / 'tests.tsv', sep='\t', index=False, float_format='%.10g')
    wide.to_csv(out / 'bin_signal.tsv', sep='\t', index=False, float_format='%.10g')
    n_class = cls.value_counts().to_dict()
    facts = {'classes': mode, 'track_column': col, 'bins': len(track), 'bins_per_class': n_class,
             'signals': track_facts, 'seconds': timer.seconds(),
             'tool': 'pyBigWig stats mean exact (bigWig) or covered-base mean (bedGraph); scipy mannwhitneyu two-sided, '
                     'spearmanr; Benjamini-Hochberg over the table', **spatial_facts}
    for name, f in track_facts.items():
        if f['chromosomes_not_in_track']:
            notes.append(f'{name}: no values on {", ".join(f["chromosomes_not_in_track"][:8])} (chromosomes the track '
                         'does not have)')
        if f['bins_with_value'] < 0.5 * f['bins']:
            notes.append(f'{name}: only {f["bins_with_value"]} of {f["bins"]} bins have a value')
    if mode == 'labels' and 'estimate_kind' in tests and tests.estimate_kind.eq('difference').any():
        notes.append('signals with negative values (log ratios) or a median not above zero have estimate = class median '
                     'minus the median of all labelled bins, not a ratio: ' +
                     ', '.join(sorted(tests.loc[tests.estimate_kind.eq('difference'), 'signal'].unique())))
    write_result(job, tables={'tests': out / 'tests.tsv', 'bin_signal': out / 'bin_signal.tsv'}, facts=facts,
                 notes=notes)


if __name__ == '__main__':
    main()

"""interval_mark_change: a mark's change over each interval (domains, segments) between a reference and a condition,
read two ways from the same job: differential events counted (rows of a differential-calling table that overlap the
interval) and peak coverage compared (the share of the interval's bases under each replicate's peaks, mean per side,
condition less reference). With x (a per-interval table, e.g. object_change's objects), the Spearman association of x
with each reading, as feature_association computes it, side by side.

Inputs: intervals (a table or BED: chrom, start, end, other columns kept), events (optional: a table or BED of
differential events; event_q_column / event_q_max select rows, direction_column / up_value split them),
reference_peaks / condition_peaks (optional: lists of BED files, one per replicate), x (optional: a per-interval table
joined on chrom, start, end).

bedtools 2.31.0 (`bedtools coverage -a intervals -b <features>`: the number of features overlapping each interval by
1 bp or more and the bases they cover, merged) counts the events and measures each replicate's peak coverage.
Association lines: feature_association's associate() (Spearman, object bootstrap, circular shifts of y along each
chromosome's intervals, chromosome-arm block interval), on x against n_events, against n_events given log10 span
(least-squares line removed from both), and against abs_signal_change."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _spatial import arm_blocks, headline
import feature_association as fa

KEY = ['chrom', 'start', 'end']
STATS = ['spearman', 'spearman_low', 'spearman_high', 'spearman_block_low', 'spearman_block_high', 'p_perm', 'n']


def read_bedlike(path, what):
    """A table with chrom, start, end (header), or a BED without a header (first three columns)."""
    t = pd.read_csv(path, sep='\t', comment=None, low_memory=False)
    if all(c in t.columns for c in KEY):
        return t
    t = pd.read_csv(path, sep='\t', header=None, comment='#', low_memory=False)
    if t.shape[1] < 3 or not pd.api.types.is_numeric_dtype(t[1]) or not pd.api.types.is_numeric_dtype(t[2]):
        raise ValueError(f'{what} {path}: needs chrom, start, end columns (a header naming them, or BED columns 1-3)')
    return t.rename(columns={0: 'chrom', 1: 'start', 2: 'end'}).rename(columns=lambda c: c if isinstance(c, str) else f'col{c + 1}')


def respell(names, frame):
    """Chromosome names of frame spelled as in names when they differ only by a 'chr' prefix."""
    names = set(map(str, names))
    bare = {c.removeprefix('chr'): c for c in names}
    return frame.assign(chrom=[c if c in names else bare.get(c.removeprefix('chr'), c) for c in frame.chrom.astype(str)])


def coverage(intervals_bed, features, tmp, tag):
    """bedtools coverage: (count of overlapping features, covered bases) per interval, in the intervals' order."""
    fb = Path(tmp) / f'{tag}.bed'
    features[KEY].astype({'start': np.int64, 'end': np.int64}).to_csv(fb, sep='\t', header=False, index=False)
    res = subprocess.run(['bedtools', 'coverage', '-a', str(intervals_bed), '-b', str(fb)], capture_output=True,
                         text=True, check=True)
    rows = [line.split('\t') for line in res.stdout.splitlines() if line]
    out = pd.DataFrame(rows).iloc[:, [3, -4, -3]].astype(np.int64)
    out.columns = ['_id', 'count', 'covered_bp']
    return out.sort_values('_id').set_index('_id')


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    ins = job['inputs']
    if isinstance(ins.get('intervals'), (list, dict)):
        raise ValueError('intervals: give one table of intervals (a path or a group result), not one per sample')
    iv = read_bedlike(ins['intervals'], 'intervals')
    iv = iv.assign(start=pd.to_numeric(iv.start).astype(np.int64), end=pd.to_numeric(iv.end).astype(np.int64))
    if iv.duplicated(KEY).any():
        raise ValueError('intervals: one row per interval (chrom, start, end repeat)')
    if (iv.end <= iv.start).any():
        raise ValueError('intervals: end must lie after start')
    tmp = Path(job.get('tmp') or out)
    bed = tmp / 'intervals.bed'
    iv.assign(_id=np.arange(len(iv)))[[*KEY, '_id']].to_csv(bed, sep='\t', header=False, index=False)
    table = iv.copy()
    table['length_bp'] = table.end - table.start
    facts, notes = {'n_intervals': int(len(iv)), 'tool': 'bedtools 2.31.0 coverage'}, []
    names = iv.chrom.astype(str).unique()

    have_events = bool(ins.get('events'))
    if have_events:
        ev = respell(names, read_bedlike(ins['events'], 'events'))
        n_rows = len(ev)
        qcol = p.get('event_q_column')
        if qcol:
            if qcol not in ev.columns:
                raise ValueError(f'events has no column {qcol!r} (event_q_column); columns: {list(ev.columns)}')
            ev = ev[pd.to_numeric(ev[qcol], errors='coerce') <= float(p['event_q_max'])]
        dcol = p.get('direction_column')
        cov = coverage(bed, ev, tmp, 'events')
        table['n_events'] = cov['count'].to_numpy()
        table['event_bp'] = cov['covered_bp'].to_numpy()
        table['event_fraction'] = table.event_bp / table.length_bp
        table['events_per_mb'] = table.n_events / table.length_bp * 1e6
        if dcol:
            if dcol not in ev.columns:
                raise ValueError(f'events has no column {dcol!r} (direction_column); columns: {list(ev.columns)}')
            up = ev[dcol].astype(str).eq(str(p['up_value']))
            table['n_events_up'] = coverage(bed, ev[up], tmp, 'up')['count'].to_numpy()
            table['n_events_down'] = coverage(bed, ev[~up], tmp, 'down')['count'].to_numpy()
            table['net_events'] = table.n_events_up - table.n_events_down
        facts.update(event_rows=int(n_rows), events=int(len(ev)),
                     event_selection=(f'{qcol} <= {p["event_q_max"]}' if qcol else 'every row of events'))
        notes.append(f'events: {len(ev)} of {n_rows} rows' + (f' at {qcol} <= {p["event_q_max"]}' if qcol else '')
                     + f'; {int((table.n_events > 0).sum())} of {len(table)} intervals overlap one or more')

    sides = {}
    for side in ('reference', 'condition'):
        paths = ins.get(f'{side}_peaks') or []
        if isinstance(paths, (str, Path)):
            paths = [paths]
        if isinstance(paths, dict):
            paths = list(paths.values())
        fracs = []
        for i, path in enumerate(paths):
            peaks = respell(names, read_bedlike(path, f'{side}_peaks'))
            frac = coverage(bed, peaks, tmp, f'{side}{i}')['covered_bp'].to_numpy() / table.length_bp.to_numpy()
            table[f'{side}_cover_r{i + 1}'] = frac
            fracs.append(frac)
        if fracs:
            sides[side] = len(fracs)
            table[f'{side}_cover'] = np.mean(fracs, axis=0)
    have_signal = len(sides) == 2
    if sides and not have_signal:
        raise ValueError('signal: give reference_peaks and condition_peaks together (each a list of BED, one per replicate)')
    if have_signal:
        table['signal_change'] = table.condition_cover - table.reference_cover
        table['abs_signal_change'] = table.signal_change.abs()
        facts.update(reference_replicates=sides['reference'], condition_replicates=sides['condition'])
    if not have_events and not have_signal:
        raise ValueError('give events (differential calls) or reference_peaks and condition_peaks (peak sets), or both')

    summary = {'n_intervals': len(table), 'median_length_bp': float(table.length_bp.median())}
    if have_events:
        summary.update(n_events=int(facts['events']), intervals_with_events=int((table.n_events > 0).sum()),
                       mean_events_per_mb=float(table.events_per_mb.mean()))
    if have_signal:
        summary.update(mean_signal_change=float(table.signal_change.mean()),
                       mean_abs_signal_change=float(table.abs_signal_change.mean()))
    if have_events and have_signal:
        from scipy import stats
        r = stats.spearmanr(table.events_per_mb, table.abs_signal_change)
        summary['events_signal_spearman'] = float(r.statistic)

    if ins.get('x'):
        x = fa.read_input(ins['x'])
        xc = fa.column_of(x.columns, p.get('x_column') or 'change')
        x = respell(names, x)
        missing = [c for c in KEY if c not in x.columns]
        if missing:
            raise ValueError(f'x has no columns {missing}: it is joined to the intervals on chrom, start, end')
        if x.duplicated(KEY).any():
            raise ValueError('x has several rows for one interval: give one condition (one row per interval)')
        scale, scale_x, scale_note = fa.other_scale(x, xc)
        joined = table.merge(x[KEY].assign(_x=pd.to_numeric(x[xc], errors='coerce').to_numpy(),
                                           **({'_x_other': scale_x} if scale else {})), on=KEY, how='left')
        facts.update(x_column=xc, intervals_with_x=int(np.isfinite(joined._x).sum()))
        lines = [('events', 'n_events', False), ('events_given_span', 'n_events', True), ('signal', 'abs_signal_change', False)]
        if scale:                   # the event line with x on the change's other scale (object_change)
            lines.append(('events_other_scale', 'n_events', False))
            facts['other_scale'] = scale
            notes.append(scale_note.replace('spearman_other_scale', 'spearman_events_other_scale (the event count)'))
        arms = (job.get('references') or {}).get('arms')
        block, _, kind = arm_blocks(joined.chrom.astype(str), joined.start.to_numpy(np.int64), arms, notes)
        spatial = {'draws': int(p['permutations']), 'seed': int(p['seed'])}
        notes.append(headline('the reading rotated along each chromosome\'s intervals, x fixed', spatial['draws'], kind,
                              p='spearman_p', unit='intervals'))
        for name, col, given_span in lines:
            if col not in joined:
                continue
            xs = joined._x_other if name.endswith('_other_scale') else joined._x
            f = pd.DataFrame({'_x': xs.to_numpy(float), '_y': pd.to_numeric(joined[col]).to_numpy(float),
                              '_chrom': joined.chrom.astype(str).to_numpy(), '_pos': joined.start.to_numpy(np.int64),
                              '_block': block, '_covariate': np.log10(joined.length_bp.to_numpy(float))})
            rows = fa.associate(f, [], dict(x=xc, x_column=xc, y=col, y_column=col), None, None,
                                'log10 span' if given_span else None, int(p['bootstrap_reps']), int(p['bootstrap_seed']),
                                0.025, spatial)
            row = rows[rows.scope.eq('residual_covariate' if given_span else 'all')].iloc[0]
            for c in STATS:
                key = (f'spearman_{name}' + c[len('spearman'):] if c.startswith('spearman')
                       else f'n_intervals_{name}' if c == 'n' else f'{c}_{name}')
                summary[key] = row[c]
        if len(joined) and not np.isfinite(joined._x).any():
            raise ValueError(f'no interval of x matches one of intervals on chrom, start, end (x column {xc!r})')

    table.to_csv(out / 'intervals.tsv', sep='\t', index=False, float_format='%.10g')
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.10g')
    facts['seconds'] = timer.seconds()
    write_result(job, tables={'intervals': out / 'intervals.tsv', 'summary': out / 'summary.tsv'}, facts=facts,
                 notes=notes)


if __name__ == '__main__':
    main()

"""interval_mark_change on hand-counted intervals: events overlapping by 1 bp or more (one spanning two intervals counts
in both), the q cut and the up/down split, peak coverage per replicate and its change, and with x the association lines
beside each other (events, events given span, signal)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fixture import job, parameters  # noqa: E402


def write(path, frame, header=True):
    frame.to_csv(path, sep='\t', index=False, header=header)
    return str(path)


def main():
    root = Path(tempfile.mkdtemp())
    iv = pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr2'], 'start': [0, 1000, 0], 'end': [1000, 3000, 500],
                       'name': ['a', 'b', 'c']})
    ev = pd.DataFrame({'chrom': ['1', 'chr1', 'chr1', 'chr1', 'chr2'], 'start': [100, 900, 1500, 2990, 100],
                       'end': [200, 1100, 1600, 3500, 200], 'padj': [0.01, 0.02, 0.2, 0.001, 0.04],
                       'Event': ['Up', 'Down', 'Up', 'Up', 'Down']})
    ref = [write(root / 'r1.bed', pd.DataFrame({'c': ['chr1'], 's': [0], 'e': [500]}), False),
           write(root / 'r2.bed', pd.DataFrame({'c': ['chr1'], 's': [0], 'e': [300]}), False)]
    cond = [write(root / 'c1.bed', pd.DataFrame({'c': ['chr1', 'chr1'], 's': [0, 1000], 'e': [100, 2000]}), False)]
    params = parameters('interval_mark_change', event_q_column='padj', direction_column='Event')
    res = job(root / 'a', 'interval_marks.py', {'intervals': write(root / 'iv.tsv', iv), 'events': write(root / 'ev.tsv', ev),
                                                 'reference_peaks': ref, 'condition_peaks': cond}, params)
    t = pd.read_csv(res['tables']['intervals'], sep='\t')
    # q <= 0.05 keeps rows 0, 1, 3, 4; row 1 (900-1100) overlaps a and b; row 3 (2990-3500) overlaps b
    assert t.n_events.tolist() == [2, 2, 1], t.n_events.tolist()
    assert t.n_events_up.tolist() == [1, 1, 0] and t.n_events_down.tolist() == [1, 1, 1], t[['n_events_up', 'n_events_down']]
    assert t.event_bp.tolist() == [200, 110, 100], t.event_bp.tolist()
    assert np.allclose(t.reference_cover, [0.4, 0, 0]) and np.allclose(t.condition_cover, [0.1, 0.5, 0])
    assert np.allclose(t.signal_change, [-0.3, 0.5, 0]) and t.name.tolist() == ['a', 'b', 'c']
    s = pd.read_csv(res['tables']['summary'], sep='\t')
    assert int(s.n_events.iloc[0]) == 4 and int(s.intervals_with_events.iloc[0]) == 3

    # with x: many intervals where x follows the event count by span and the signal not at all
    rng = np.random.default_rng(1)
    n = 240
    starts = np.arange(n) * 2_000_000
    span = rng.integers(100_000, 1_500_000, n)
    big = pd.DataFrame({'chrom': np.repeat(['chr1', 'chr2', 'chr3'], n // 3), 'start': starts, 'end': starts + span})
    evs = []
    for r in big.itertuples():
        for _ in range(rng.poisson((r.end - r.start) / 1e5)):
            a = int(rng.integers(r.start, r.end - 100))
            evs.append((r.chrom, a, a + 100))
    evs = pd.DataFrame(evs, columns=['chrom', 'start', 'end'])
    x = big.assign(change=span + rng.normal(scale=2e5, size=n))
    peaks = {}
    for side in ('ref', 'cond'):
        rows = [(r.chrom, r.start, r.start + 1 + int(rng.uniform(0, 0.5) * (r.end - r.start))) for r in big.itertuples()]
        peaks[side] = [write(root / f'{side}.bed', pd.DataFrame(rows), False)]
    res = job(root / 'x', 'interval_marks.py',
              {'intervals': write(root / 'big.tsv', big), 'events': write(root / 'evs.tsv', evs),
               'reference_peaks': peaks['ref'], 'condition_peaks': peaks['cond'], 'x': write(root / 'x.tsv', x)},
              parameters('interval_mark_change', bootstrap_reps=200, permutations=200))
    s = pd.read_csv(res['tables']['summary'], sep='\t')
    assert s.spearman_events.iloc[0] > 0.5, s.spearman_events
    assert abs(s.spearman_signal.iloc[0]) < 0.2 and abs(s.spearman_events_given_span.iloc[0]) < 0.3, s.filter(like='spearman')
    for c in ('spearman_events_block_low', 'spearman_events_block_high', 'p_perm_events', 'spearman_signal_block_high'):
        assert np.isfinite(s[c].iloc[0]), c
    assert 'spearman_events_other_scale' not in s.columns          # x has one scale only
    # x object_change's change with both scales: the event line again on the other one (here a ratio unrelated to span)
    from scipy import stats
    x2 = x.assign(change_difference=x.change, change_log2_ratio=rng.normal(size=n), change_scale='difference')
    res = job(root / 'x2', 'interval_marks.py',
              {'intervals': write(root / 'big.tsv', big), 'events': write(root / 'evs.tsv', evs),
               'reference_peaks': peaks['ref'], 'condition_peaks': peaks['cond'], 'x': write(root / 'x2.tsv', x2)},
              parameters('interval_mark_change', bootstrap_reps=200, permutations=200))
    s2 = pd.read_csv(res['tables']['summary'], sep='\t').iloc[0]
    iv = pd.read_csv(res['tables']['intervals'], sep='\t').merge(x2, on=['chrom', 'start', 'end'])
    assert np.isclose(s2.spearman_events, s.spearman_events.iloc[0])
    assert np.isclose(s2.spearman_events_other_scale, stats.spearmanr(iv.change_log2_ratio, iv.n_events).statistic)
    assert abs(s2.spearman_events_other_scale) < 0.2 and np.isfinite(s2.p_perm_events_other_scale), s2.filter(like='other')
    print('ok: counts, coverage, association lines, other scale')


if __name__ == '__main__':
    main()

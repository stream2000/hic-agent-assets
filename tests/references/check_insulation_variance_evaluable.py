"""insulation_variance reads the track's evaluable bins: finite scores outside the mask (chromosome ends, next to
masked bins) do not enter the variance or the interquartile ranges, pooled or per chromosome. The interquartile range
after the slow variation, against a hand computation with pandas (a centred rolling mean of 2h + 1 bins over the
evaluable scores, at least h + 1 of them; numpy percentiles): on a track with a slow wave, dips, masked bins and
chromosome ends, and on a track shorter than half the slow window (no residual: empty, with a note)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
rng = np.random.default_rng(3)
rows = []
for chrom in ('chr1', 'chr2'):
    for i in range(200):
        edge = i < 10 or i >= 190
        rows.append({'chrom': chrom, 'start': i * 1000, 'end': (i + 1) * 1000, 'is_bad_bin': False,
                     'log2_insulation_score': rng.normal(0, 2.0 if edge else 0.2), 'n_valid_pixels': 50,
                     'boundary_strength': np.nan, 'is_boundary': False, 'evaluable': not edge, 'window_bp': 10_000})
track = pd.DataFrame(rows)
track.to_csv(root / 'track.tsv', sep='\t', index=False)
r = job(root / 'job', 'insulation_variance.py', {'track': str(root / 'track.tsv')}, parameters('insulation_variance'))
v = pd.read_csv(r['tables']['variance'], sep='\t').iloc[0]
inside = track.loc[track.evaluable, 'log2_insulation_score']
assert np.isclose(v['variance'], inside.var(ddof=0)) and v['n_evaluable'] == len(inside), v
by = pd.read_csv(r['tables']['by_chrom'], sep='\t').set_index('chrom')
for chrom, g in track[track.evaluable].groupby('chrom'):
    assert np.isclose(by.loc[chrom, 'variance'], g.log2_insulation_score.var(ddof=0)), by
iqr = lambda x: np.subtract(*np.percentile(x, [75, 25]))
assert np.isclose(v['iqr'], iqr(inside)), v
assert np.isnan(v['residual_iqr']) and v['n_residual'] == 0, v          # 200 kb chromosomes, 2 Mb slow window
assert any(f"{int(v['slow_window_bp'])} bp" in n for n in r['notes']), r['notes']   # the note names the window


def hand_residual(t, slow_bp, size):
    h = slow_bp // size // 2
    out = []
    for _, g in t.groupby('chrom', sort=False):
        s = g.log2_insulation_score.where(g.evaluable)
        slow = s.rolling(2 * h + 1, center=True, min_periods=h + 1).mean()
        out.append((s - slow).dropna())
    return pd.concat(out)


# a slow wave (period 120 bins), domain-scale dips every 15 bins, noise, masked bins and evaluable-less ends
rows = []
for chrom, n in (('chr1', 400), ('chr2', 260)):
    for i in range(n):
        dip = -0.8 if i % 15 == 0 else 0.0
        masked = i < 6 or i >= n - 6 or (chrom == 'chr1' and 150 <= i < 175) or rng.random() < 0.05
        rows.append({'chrom': chrom, 'start': i * 1000, 'end': (i + 1) * 1000, 'is_bad_bin': False,
                     'log2_insulation_score': 0.6 * np.sin(2 * np.pi * i / 120) + dip + rng.normal(0, 0.1),
                     'n_valid_pixels': 50, 'boundary_strength': np.nan, 'is_boundary': False, 'evaluable': not masked,
                     'window_bp': 10_000})
slow = pd.DataFrame(rows)
slow.to_csv(root / 'slow.tsv', sep='\t', index=False)
r = job(root / 'slow', 'insulation_variance.py', {'track': str(root / 'slow.tsv')},
        parameters('insulation_variance', slow_window=40_000))
v = pd.read_csv(r['tables']['variance'], sep='\t').iloc[0]
res = hand_residual(slow, 40_000, 1000)
assert v['n_residual'] == len(res) and np.isclose(v['residual_iqr'], iqr(res), rtol=1e-12), (v, len(res), iqr(res))
assert v['slow_window_bp'] == 41_000, v
inside = slow.loc[slow.evaluable, 'log2_insulation_score']
assert np.isclose(v['iqr'], iqr(inside)) and v['residual_iqr'] < 0.7 * v['iqr'], v    # the wave is taken out
by = pd.read_csv(r['tables']['by_chrom'], sep='\t').set_index('chrom')
for chrom, g in slow.groupby('chrom'):
    assert np.isclose(by.loc[chrom, 'residual_iqr'], iqr(hand_residual(g, 40_000, 1000)), rtol=1e-12), by
print('ok')

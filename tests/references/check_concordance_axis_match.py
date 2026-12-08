"""e1_concordance axis_match.tsv: where two maps' axes are different structures (their r^2 under 0.5 while an axis
follows the other map's vector of another number), the region is left out of the pair's readings and of the condition
comparison, and by_sample names it (a validity problem). Different vectors of different patterns are flagged; one
vector number that is two structures (the eigenvalue order changed) is; every map on one structure is not; a
differently numbered vector that is the same pattern is not. Maps decomposed in different regions are refused."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from _fixture import BIN, SET, job, parameters, result_table
from hicrun.result import declared_problems

root = Path(sys.argv[1])
rng = np.random.default_rng(1)
n = 300                       # chr1 bins 0-149 the p arm, 150-299 the q arm (the region column of the tracks)
pos = np.arange(n)
pattern = np.sin(pos / 7.)    # the compartment pattern
trend = np.cos(pos / 40.)     # another leading vector: an arm-wide trend
ARMS = np.where(pos < 150, 'chr1_p', 'chr1_q')


def track(label, axis_q=None, swap=False, whole=False, mixed=False):
    """E1_raw = the pattern, E2_raw = the trend (swap: the other way round, as when the eigenvalue order changes);
    E1 = E1_raw, or on the q arm the vector axis_q names (as axis=gc or axis=genes write it)."""
    e1 = pattern + rng.normal(0, 0.05, n)
    e2 = trend + rng.normal(0, 0.05, n)
    if swap:
        e1, e2 = e2, e1
    axis = e1.copy()
    if axis_q == 'E2':
        axis[150:] = e2[150:]
    path = root / f'{label}.tsv'
    rows = pd.DataFrame({'chrom': 'chr1', 'start': pos * BIN, 'end': (pos + 1) * BIN, 'E1': axis, 'E1_raw': e1,
                         'E2_raw': e2, 'region': 'chr1' if whole else ARMS})
    if mixed:
        rows = pd.concat([rows, rows.assign(chrom='chrX', region=np.char.replace(ARMS, 'chr1', 'chrX'))],
                         ignore_index=True)
        if label == 'ctrl2':
            rows.loc[130 + 150:149 + 150, 'E1'] = np.nan
    rows.to_csv(path, sep='\t', index=False, float_format='%.10g')
    return path


def run(name, tracks, **params):
    return job(root / name, 'concordance.py', {'tracks': tracks},
               parameters('e1_concordance', reference_condition='ctrl', **params))


record = yaml.safe_load((SET / 'measures' / 'e1_concordance.yaml').read_text())
items = lambda paths: [{'label': l, 'path': str(p), 'group': l.rstrip('0123456789'), 'unit': l} for l, p in paths]

# the knockdown map took E2 (the trend) on the q arm, the controls E1 there: two structures on that arm, left out
result = run('mismatch', items([('ctrl1', track('ctrl1', mixed=True)), ('ctrl2', track('ctrl2', mixed=True)),
                                  ('kd1', track('kd1', 'E2', mixed=True))]))
match = result_table(result, 'axis_match')
row = match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1') & (match.region == 'chr1_q')].iloc[0]
p_arm = match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1') & (match.region == 'chr1_p')].iloc[0]
assert (row.vector_a, row.vector_b) == ('E1', 'E2') and row.other_structure == True, row  # noqa: E712
assert p_arm.other_structure == False, p_arm  # noqa: E712
pairs = result_table(result, 'pairs').set_index(['sample_a', 'sample_b'])
assert pairs.loc[('ctrl1', 'kd1'), 'bins_left_out'] == 150 and pairs.loc[('ctrl1', 'kd1'), 'n'] == 150
assert pairs.loc[('ctrl1', 'kd1'), 'frac_switched'] < 0.1 and pairs.loc[('ctrl1', 'ctrl2'), 'bins_left_out'] == 0
by = result_table(result, 'by_sample').set_index('sample')
assert by.loc['kd1', 'regions_other_structure'] == 2 and by.loc['ctrl1', 'regions_other_structure'] == 0, by
assert by.loc['kd1', 'mean_switched_to_reference'] < 0.1, by.loc['kd1']        # the q arm's "switches" left out
cs = result_table(result, 'consensus_switches').iloc[0]
assert cs.bins_left_out == 130 and cs.regions_left_out == 'chr1_q' and cs.n_mean_A + cs.n_mean_B == 150, cs
found = declared_problems(record, result_table(result, 'by_sample').to_dict('records'))
assert [(f['kind'], f['n'], f['of'], f['items']) for f in found] == [('validity', 1, 3, ['kd1'])], found


# split halves: the condition's halves are empty on the same bins, its count and its chance alike
def halves(label, q_trend=False):
    h = {}
    for k in (1, 2):
        v = pattern + rng.normal(0, 0.05, n)
        if q_trend:
            v[150:] = trend[150:] + rng.normal(0, 0.05, 150)
        h[f'E1_half{k}'] = v
    path = root / f'{label}_halves.tsv'
    pd.DataFrame({'chrom': 'chr1', 'start': pos * BIN, 'end': (pos + 1) * BIN, **h}).to_csv(path, sep='\t', index=False)
    return {'label': label, 'path': str(path)}


result = job(root / 'split', 'concordance.py',
             {'tracks': items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', 'E2'))]),
              'halves': [halves('ctrl1'), halves('kd1', q_trend=True)]},
             parameters('e1_concordance', reference_condition='ctrl'))
split = result_table(result, 'split_switching').iloc[0]
assert (split.sample_condition, split.sample_reference) == ('kd1', 'ctrl1'), split
assert split.bins == 150 and split.bins_left_out == 150 and split.n_same_way < 15, split

# one vector number on both maps, two structures: the knockdown's eigenvalue order changed on both arms (its E1 is the
# trend) and every map keeps E1 (the case of an arm step as E1)
result = run('numbered', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', swap=True))]))
cells = result_table(result, 'axis_match').query("sample_b == 'kd1'")
assert (cells.vector_a == cells.vector_b).all() and cells.other_structure.all(), cells

# every map on E1 and one structure: nothing flagged, nothing left out, no problem
result = run('same', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1'))]))
assert not result_table(result, 'axis_match').other_structure.any()
assert declared_problems(record, result_table(result, 'by_sample').to_dict('records')) == []
assert (result_table(result, 'pairs').bins_left_out == 0).all()

# the knockdown's eigenvalue order changed (its E2 is the pattern) and its axis took E2 on the q arm: differently
# numbered, one pattern, not flagged
result = run('swap', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', 'E2', swap=True))]))
row = result_table(result, 'axis_match').query("sample_a == 'ctrl1' and sample_b == 'kd1' and region == 'chr1_q'").iloc[0]
assert row.vector_a != row.vector_b and row.other_structure == False, row  # noqa: E712

# a map decomposed whole against maps decomposed per arm: refused
try:
    run('whole', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', whole=True))]))
except ValueError as e:
    assert 'different regions' in str(e), e
else:
    raise AssertionError('maps decomposed in different regions were compared')
print('ok')

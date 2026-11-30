"""e1_concordance axis_match.tsv: per pair and region, which leading vector each map's axis is (read from its
E<k>_raw columns), whether the two are the same, and the r and switched fraction on the two axes and on E1 of both;
with reference_condition, per sample the regions on another vector than a compared reference sample, a declared
problem. Where two maps took different vectors of different patterns the axes do not correlate and about half the bins
read as switched while E1 of both agrees; a differently numbered vector that is the same pattern correlates; every map
on E1 gives no problem; tracks without the leading vectors give no table."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from _fixture import BIN, SET, job, parameters, result_table
from hicrun.result import declared_problems

root = Path(sys.argv[1])
rng = np.random.default_rng(1)
n = 300                       # chr1 bins 0-149 the p arm, 150-299 the q arm (the arms table below)
pos = np.arange(n)
pattern = np.sin(pos / 7.)    # the compartment pattern
trend = np.cos(pos / 40.)     # another leading vector: an arm-wide trend
arms = root / 'arms.tsv'
pd.DataFrame({'chrom': ['chr1', 'chr1'], 'start': [0, 150 * BIN], 'end': [150 * BIN, n * BIN],
              'name': ['chr1_p', 'chr1_q']}).to_csv(arms, sep='\t', index=False)


def track(label, axis_q=None, swap=False):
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
    pd.DataFrame({'chrom': 'chr1', 'start': pos * BIN, 'end': (pos + 1) * BIN, 'E1': axis, 'E1_raw': e1,
                  'E2_raw': e2}).to_csv(path, sep='\t', index=False, float_format='%.10g')
    return path


def run(name, tracks, **params):
    return job(root / name, 'concordance.py', {'tracks': tracks},
               parameters('e1_concordance', reference_condition='ctrl', **params), refs={'arms': str(arms)})


record = yaml.safe_load((SET / 'measures' / 'e1_concordance.yaml').read_text())
items = lambda paths: [{'label': l, 'path': str(p), 'group': l.rstrip('0123456789'), 'unit': l} for l, p in paths]

# the knockdown map took E2 (the trend) on the q arm, the controls E1 there: two patterns on that arm
result = run('mismatch', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', 'E2'))]))
match = result_table(result, 'axis_match')
row = match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1') & (match.region == 'chr1_q')].iloc[0]
assert (row.vector_a, row.vector_b, row.same_vector) == ('E1', 'E2', False), row
assert abs(row.pearson) < 0.3 and row.frac_switched > 0.25, row                  # two patterns: no r, many "switches"
assert row.pearson_E1 > 0.9 and row.frac_switched_E1 < 0.1, row                   # E1 of both: one pattern
p_arm = match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1') & (match.region == 'chr1_p')].iloc[0]
assert p_arm.same_vector and p_arm.pearson > 0.9, p_arm
by = result_table(result, 'by_sample').set_index('sample')
assert by.loc['kd1', 'regions_other_vector'] == 1 and by.loc['kd1', 'regions_compared'] == 2, by
assert by.loc['ctrl1', 'regions_other_vector'] == 0 and by.loc['ctrl2', 'regions_other_vector'] == 0
assert by.loc['kd1', 'switched_other_vector'] > 0.25 and by.loc['kd1', 'switched_other_vector_E1'] < 0.1
assert by.loc['kd1', 'regions_other_vector_names'] == 'kd1: chr1_q E2 against E1', by.loc['kd1']
assert any(note.startswith('kd1: in 1 of 2 regions its axis is another leading vector') and 'chr1_q (E2 against E1)' in note
           for note in result['notes']), result['notes']
found = declared_problems(record, result_table(result, 'by_sample').to_dict('records'))
assert [(f['kind'], f['n'], f['of'], f['items']) for f in found] == [('depends on choice', 1, 3, ['kd1'])], found
assert 'r_other_vector' in found[0]['text'] and 'axis_match.tsv' in found[0]['text'], found[0]

# every map on E1: one vector everywhere, no problem
result = run('same', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1'))]))
assert result_table(result, 'axis_match').same_vector.all()
assert declared_problems(record, result_table(result, 'by_sample').to_dict('records')) == []
assert not any('another leading vector' in note for note in result['notes'])

# the knockdown's eigenvalue order changed (its E2 is the pattern) and its axis took E2 on the q arm: differently
# numbered, one pattern; the r of the two axes says so
result = run('swap', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', 'E2', swap=True))]))
row = result_table(result, 'axis_match').query("sample_a == 'ctrl1' and sample_b == 'kd1' and region == 'chr1_q'").iloc[0]
assert not row.same_vector and row.pearson > 0.9 and row.frac_switched < 0.1, row

# tracks without their leading vectors (a mean track, an external table): no axis_match table, the facts say why
plain = []
for label in ('ctrl1', 'ctrl2', 'kd1'):
    path = root / f'{label}.plain.tsv'
    pd.read_csv(track(label), sep='\t')[['chrom', 'start', 'end', 'E1']].to_csv(path, sep='\t', index=False)
    plain.append((label, path))
result = run('plain', items(plain))
assert 'axis_match' not in result['tables'] and 'why_not' in result['facts']['axis_match'], result['facts']
assert 'regions_other_vector' not in result_table(result, 'by_sample')
print('ok')

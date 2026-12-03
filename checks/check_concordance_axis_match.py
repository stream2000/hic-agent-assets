"""e1_concordance axis_match.tsv: per pair and region (the view regions the maps were decomposed in, their region
column), which leading vector each map's axis is (read from its E<k>_raw columns), whether the two are the same, the
signed r of every pair of leading vectors, and the r and switched fraction on the two axes and on E1 of both;
where the two axes are different structures (their r^2 under 0.5 while an axis follows the other map's vector of
another number), the region is left out of the pair's readings and of the condition comparison, and by_sample names
it (a validity problem). Different vectors of different patterns are flagged; a differently numbered vector that is
the same pattern is not; one vector number that is two structures (the eigenvalue order changed) is; every map on one
structure gives no problem; tracks without the leading vectors give no table."""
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


def track(label, axis_q=None, swap=False, whole=False):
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
                  'E2_raw': e2, 'region': 'chr1' if whole else ARMS}).to_csv(path, sep='\t', index=False,
                                                                            float_format='%.10g')
    return path


def run(name, tracks, **params):
    return job(root / name, 'concordance.py', {'tracks': tracks},
               parameters('e1_concordance', reference_condition='ctrl', **params))


record = yaml.safe_load((SET / 'measures' / 'e1_concordance.yaml').read_text())
items = lambda paths: [{'label': l, 'path': str(p), 'group': l.rstrip('0123456789'), 'unit': l} for l, p in paths]

# the knockdown map took E2 (the trend) on the q arm, the controls E1 there: two patterns on that arm
result = run('mismatch', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', 'E2'))]))
match = result_table(result, 'axis_match')
row = match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1') & (match.region == 'chr1_q')].iloc[0]
assert (row.vector_a, row.vector_b, row.same_vector) == ('E1', 'E2', False), row
assert abs(row.pearson) < 0.3 and row.frac_switched > 0.25, row                  # two patterns: no r, many "switches"
assert row.pearson_E1 > 0.9 and row.frac_switched_E1 < 0.1, row                   # E1 of both: one pattern
# the signed r of every pair of leading vectors: a's E1 (pattern) against b's E1 high, against b's E2 (trend) low
assert row.r_E1_E1 > 0.9 and abs(row.r_E1_E2) < 0.3 and row.r_E2_E2 > 0.9, row
p_arm = match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1') & (match.region == 'chr1_p')].iloc[0]
assert p_arm.same_vector and p_arm.pearson > 0.9, p_arm
# the two axes are different structures on the q arm (r^2 < 0.5 while each axis follows the other map's vector of
# the other number), so the q arm is left out of the pair's readings and of the condition comparison
assert row.other_structure == True and "ctrl1's axis E1 follows kd1's E1" in row.other_structure_by, row  # noqa: E712
assert "kd1's axis E2 follows ctrl1's E2" in row.other_structure_by, row
assert p_arm.other_structure == False, p_arm  # noqa: E712
pairs = result_table(result, 'pairs').set_index(['sample_a', 'sample_b'])
assert pairs.loc[('ctrl1', 'kd1'), 'bins_left_out'] == 150 and pairs.loc[('ctrl1', 'kd1'), 'n'] == 150
assert pairs.loc[('ctrl1', 'kd1'), 'frac_switched'] < 0.1 and pairs.loc[('ctrl1', 'ctrl2'), 'bins_left_out'] == 0
by = result_table(result, 'by_sample').set_index('sample')
assert by.loc['kd1', 'regions_other_structure'] == 1 and by.loc['kd1', 'regions_compared'] == 2, by
assert by.loc['ctrl1', 'regions_other_structure'] == 0 and by.loc['ctrl2', 'regions_other_structure'] == 0
assert by.loc['kd1', 'regions_other_structure_names'].startswith('kd1: chr1_q against ctrl'), by.loc['kd1']
assert by.loc['kd1', 'mean_switched_to_reference'] < 0.1, by.loc['kd1']        # the q arm's "switches" left out
cs = result_table(result, 'consensus_switches').iloc[0]
assert cs.bins_left_out == 150 and cs.n_mean_A + cs.n_mean_B == 150, cs
bins = result_table(result, 'consensus_bins')
assert (bins.class_kd[150:] == 'left out').all() and bins.mean_E1_kd[150:].isna().all()
assert result['facts']['bins_left_out_by_condition'] == {'kd': 150}
assert any('left out of the condition comparison' in x for x in result['facts']['on_these_data'])
assert any('compare different structures' in note for note in result['notes']), result['notes']
found = declared_problems(record, result_table(result, 'by_sample').to_dict('records'))
assert [(f['kind'], f['n'], f['of'], f['items']) for f in found] == [('validity', 1, 3, ['kd1'])], found
assert 'regions_other_structure_names' in found[0]['text'] and 'axis_match.tsv' in found[0]['text'], found[0]

# split halves: the same q arm is left out of the pair's split-half switching, its count and its chance alike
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
# trend) and every map keeps E1. same_vector says nothing is wrong; the rule finds it (the case of an arm step as E1)
result = run('numbered', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', swap=True))]))
match = result_table(result, 'axis_match')
cells = match[(match.sample_b == 'kd1')]
assert cells.same_vector.all() and cells.other_structure.all(), cells
assert all("ctrl" in x and "axis E1 follows kd1's E2" in x for x in cells.other_structure_by), list(cells.other_structure_by)
assert result_table(result, 'by_sample').set_index('sample').loc['kd1', 'regions_other_structure'] == 2

# every map on E1 and one structure: no cell flagged, nothing left out, no problem
result = run('same', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1'))]))
assert result_table(result, 'axis_match').same_vector.all() and not result_table(result, 'axis_match').other_structure.any()
assert declared_problems(record, result_table(result, 'by_sample').to_dict('records')) == []
assert (result_table(result, 'pairs').bins_left_out == 0).all()
assert not any('different structures' in note for note in result['notes'])

# the knockdown's eigenvalue order changed (its E2 is the pattern) and its axis took E2 on the q arm: differently
# numbered, one pattern; the r of the two axes says so
result = run('swap', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', 'E2', swap=True))]))
row = result_table(result, 'axis_match').query("sample_a == 'ctrl1' and sample_b == 'kd1' and region == 'chr1_q'").iloc[0]
assert not row.same_vector and row.pearson > 0.9 and row.frac_switched < 0.1 and row.other_structure == False, row  # noqa: E712

# the regions are those the maps were decomposed in: a map decomposed whole against maps per arm is compared on each
# combination, and a track with no region column on whole chromosomes
result = run('whole', items([('ctrl1', track('ctrl1')), ('ctrl2', track('ctrl2')), ('kd1', track('kd1', whole=True))]))
match = result_table(result, 'axis_match')
got = set(match[(match.sample_a == 'ctrl1') & (match.sample_b == 'kd1')].region)
assert got == {'chr1_p/chr1', 'chr1_q/chr1'}, got
assert set(match[(match.sample_a == 'ctrl1') & (match.sample_b == 'ctrl2')].region) == {'chr1_p', 'chr1_q'}
noregion = []
for label in ('ctrl1', 'ctrl2'):
    path = root / f'{label}.noregion.tsv'
    pd.read_csv(track(label), sep='\t').drop(columns='region').to_csv(path, sep='\t', index=False)
    noregion.append((label, path))
result = run('noregion', items(noregion))
assert set(result_table(result, 'axis_match').region) == {'chr1'}
assert result['facts']['axis_match']['tracks_without_regions'] == ['ctrl1', 'ctrl2']

# tracks without their leading vectors (a mean track, an external table): no axis_match table, the facts say why
plain = []
for label in ('ctrl1', 'ctrl2', 'kd1'):
    path = root / f'{label}.plain.tsv'
    pd.read_csv(track(label), sep='\t')[['chrom', 'start', 'end', 'E1']].to_csv(path, sep='\t', index=False)
    plain.append((label, path))
result = run('plain', items(plain))
assert 'axis_match' not in result['tables'] and 'why_not' in result['facts']['axis_match'], result['facts']
assert 'regions_other_structure' not in result_table(result, 'by_sample')
print('ok')

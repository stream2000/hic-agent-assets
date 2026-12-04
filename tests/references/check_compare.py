"""compare (recipes/compare.py through hicrun.api.compare), each p computed by hand:
- small n: both one-sided p-values and the two-sided one, each with the floor the design allows, exact or from draws,
  unpaired and paired apart; two units a side is a test (each value beside it), one unit a side is none; with no
  biological unit registered each library counts as one unit;
- design options: within-stratum effects (technical strata give no p; >= 3 batches give the exact sign-flip), level=
  (compare on a registry field);
- one map a condition in each batch: the difference between the batches at the reference (the yardstick) and the change
  in each batch; replicates inside a batch give none;
- pair_by on a table with one row per sample and chromosome: each sample's value the mean over its chromosomes, the
  change paired by chromosome inside each batch and averaged, its median and signs, an interval holding it; one row
  per chromosome pair weighted by pixels: the pixel-weighted mean and the delete-one-chromosome jackknife, by hand;
  chromosomes spelled with and without chr paired;
- batches read on the rows: one shared batch (the comparison inside it primary, every unit beside it, batch not
  controlled), several (van Elteren), none (no primary row, a design problem; none with no batch registered, and none
  with pairs split across the batches), a unit across batches (its other batch's library left out of the shared one),
  and the rows in another order (the same table)."""
import csv
import itertools
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from _fixture import SET, job
from hicrun import api
from hicrun.data import Dataset
from hicrun.run import JobResult

import _stats as st

root = Path(sys.argv[1])
os.environ['HICRUN_WORK'] = str(root / 'work')
os.environ['HICRUN_ASSETS'] = str(SET)
calls = []


def in_current_image(measure, label, recipe, inputs, params, refs, **kwargs):
    folder = root / f'compare-job-{len(calls)}'
    calls.append(folder)
    result = job(folder, recipe, inputs, params, refs)
    return JobResult(label, folder, result['tables'], result['files'], result['facts'], result['notes'], 0., False)


def registry(name, samples, **extra):
    path = root / f'{name}.yaml'
    path.write_text(yaml.safe_dump({'samples': samples, **extra}))
    return Dataset(name, path)


def primary(result):
    (row,) = [r for r in result.rows if str(r.get('primary')).lower() == 'true']
    return row


def rows_of(result, design):
    return [r for r in result.rows if r.get('design') == design]


close = lambda a, b: abs(float(a) - b) < 1e-5 * max(1.0, b)
with patch.object(api, 'run_job', in_current_image):
    # 2 vs 2 replicates with no unit registered: each library a unit; the condition's two above both reference units:
    # one-sided 1/6, two-sided 1/3, each its floor
    ds = registry('two', {f'{c}{i}': {'condition': c, 'replicate': i} for c in ('WT', 'KO') for i in (1, 2)})
    r = api.compare({'WT1': 1.0, 'WT2': 1.2, 'KO1': 2.0, 'KO2': 2.5}, ds, reference='WT')
    assert all(len(units) == 2 for units in r.design['units'].values()), r.design['units']
    row = primary(r)
    assert close(row['p_greater'], 1 / 6) and close(row['p_less'], 1.0) and close(row['p'], 1 / 3), row
    assert close(row['p_floor_one_sided'], 1 / 6) and close(row['p_floor'], 1 / 3), row
    assert str(row['exact']).lower() == 'true' and 'Welch' in row['parametric_test'], row
    assert json.loads(row['values']) == {'reference': [1.0, 1.2], 'condition': [2.0, 2.5]}, row
    # six registered pairs, every difference up: the paired row, one-sided 1/64, two-sided 2/64
    samples = {f'WT{i}': {'condition': 'WT'} for i in range(6)}
    samples.update({f'KO{i}': {'condition': 'KO', 'paired_control': f'WT{i}'} for i in range(6)})
    vals = {**{f'WT{i}': 1.0 + i for i in range(6)}, **{f'KO{i}': 1.5 + i + 0.1 * i for i in range(6)}}
    row = primary(api.compare(vals, registry('pairs', samples), reference='WT'))
    assert row['design'] == 'pairs' and close(row['p_greater'], 1 / 64) and close(row['p'], 2 / 64), row
    assert close(row['p_floor_one_sided'], 1 / 64) and close(row['p_floor'], 2 / 64), row
    assert 'paired t' in row['parametric_test'], row
    # one unit a side: a two-sided p of 1 whatever the values, so no test; the values and the floor instead
    ds = registry('one', {'WT1': {'condition': 'WT'}, 'KO1': {'condition': 'KO'}})
    row = [r for r in api.compare({'WT1': 1.0, 'KO1': 2.0}, ds, reference='WT').rows if r.get('scope') == 'all units'][0]
    assert row['p'] in ('', None) and 'no test' in row['test'] and close(row['p_floor'], 1.0), row

    # one unit per side, two enzyme batches: per-stratum effects, technical strata, no p
    series = {'by': 'batch', 'time': 'minutes'}
    ds = registry('enzymes', {f'{c}_{e}': {'condition': c, 'biological_unit': f'{c}_line', 'batch': e}
                              for c in ('WT', 'KO') for e in ('E1', 'E2')}, series=series)
    r = api.compare({'WT_E1': 1.0, 'WT_E2': 2.0, 'KO_E1': 0.5, 'KO_E2': 1.7}, ds, reference='WT')
    each = {x['scope']: float(x['effect']) for x in rows_of(r, 'stratum_effect')}
    assert each == {'stratum E1': -0.5, 'stratum E2': -0.3}, each
    (w,) = rows_of(r, 'within_stratum')
    assert abs(float(w['effect']) + 0.4) < 1e-9 and w['p'] in ('', None) and 'technical' in w['test'], w
    # time course: condition names carry the batch; level= and within= give one effect per batch, exact sign-flip
    samples = {}
    for b in ('b1', 'b2', 'b3'):
        samples[f'{b}_0'] = {'condition': f'G2_{b}', 'batch': b, 'minutes': 0}
        samples[f'{b}_30'] = {'condition': f'30_{b}', 'batch': b, 'minutes': 30}
    vals = {'b1_0': 1.0, 'b1_30': 0.4, 'b2_0': 2.0, 'b2_30': 1.1, 'b3_0': 1.5, 'b3_30': 1.2}
    r = api.compare(vals, registry('series', samples, series=series), reference='G2_b1', level='minutes', within='series')
    (w,) = rows_of(r, 'within_stratum')
    assert w['contrast'] == '30 vs 0' and str(w['primary']).lower() == 'true', w
    assert abs(float(w['effect']) - np.mean([-0.6, -0.9, -0.3])) < 1e-6 and float(w['p']) == 0.25 == float(w['p_floor'])

    # one map a condition in each batch: the yardstick (the batches at the reference) beside the change in each
    batches = registry('batches', {f'{c}_{e}': {'condition': c, 'unit': f'{c}_line', 'batch': e}
                                   for c in ('wt', 'ko') for e in ('E1', 'E2')})
    r = api.compare({'wt_E1': 0.149, 'wt_E2': 0.167, 'ko_E1': 0.180, 'ko_E2': 0.199}, batches, value='share', reference='wt')
    y = r.yardstick['ko vs wt']
    assert close(y['spread'], 0.018) and (y['larger'], y['of']) == (2, 2), y
    assert close(y['effects']['E1'], 0.031) and close(y['effects']['E2'], 0.032), y
    assert (r.rows[0]['strata_difference_at_reference'], r.rows[0]['strata_larger']) == ('0.018', '2 of 2'), r.rows[0]
    y = api.compare({'wt_E1': 0.10, 'wt_E2': 0.20, 'ko_E1': 0.15, 'ko_E2': 0.21}, batches, value='v',
                    reference='wt').yardstick['ko vs wt']
    assert close(y['spread'], 0.1) and (y['larger'], y['of']) == (0, 2), y
    reps = registry('reps', {f'{c}{i}_{e}': {'condition': c, 'unit': f'{c}{i}', 'batch': e}
                             for c in ('wt', 'ko') for i in (1, 2) for e in ('E1', 'E2')})
    r = api.compare({s.name: 1.0 + i for i, s in enumerate(reps.samples())}, reps, value='v', reference='wt')
    assert not r.yardstick and 'strata_larger' not in r.rows[0], r.rows[0]

    def table(name, rows):
        path = root / f'{name}.tsv'
        with open(path, 'w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]), delimiter='\t')
            w.writeheader()
            w.writerows(rows)
        return str(path)

    # pair_by chrom: the change at each chromosome inside each batch, then averaged over the batches
    share = {(s, i): 0.10 + 0.01 * i + (0.02 if s.endswith('E2') else 0) + (0.03 if s.startswith('ko') and i != 6 else
                                                                              -0.01 if s.startswith('ko') else 0)
             for s in ('wt_E1', 'wt_E2', 'ko_E1', 'ko_E2') for i in range(1, 7)}
    rows = [{'sample': s, 'chrom': f'chr{i}', 'share': v} for (s, i), v in share.items()]
    r = api.compare(table('chroms', rows), batches, value='share', reference='wt', pair_by='chrom')
    x = r.paired['ko vs wt']
    by_chrom = [np.mean([share[(f'ko_{e}', i)] - share[(f'wt_{e}', i)] for e in ('E1', 'E2')]) for i in range(1, 7)]
    assert (x['n'], x['higher'], x['lower']) == (6, 5, 1) and close(x['median'], float(np.median(by_chrom))), x
    assert close(x['change'], float(np.mean(by_chrom))) and set(x['strata']) == {'E1', 'E2'}, x
    assert x['interval'][0] <= x['change'] <= x['interval'][1] and x['interval'][0] > 0, x
    each = {u: float(v) for u, v in ((row['unit'], row['value']) for row in
                                     csv.DictReader(open(r.folder / 'units.tsv'), delimiter='\t'))}
    assert close(each['wt_line'], np.mean([share[(s, i)] for s in ('wt_E1', 'wt_E2') for i in range(1, 7)])), each
    head = (r.folder / 'paired_chrom.tsv').read_text().splitlines()[:2]
    assert head[0] == 'contrast\tchrom\tchange\tstratum_changes' and head[1].startswith('ko vs wt\tchr1\t0.03'), head
    assert (r.rows[0]['paired_by'], r.rows[0]['paired_n'], r.rows[0]['paired_interval']) == ('chrom', '6', 'chrom draws')

    # one row per chromosome pair weighted by pixels: the pixel-weighted mean; the jackknife leaves each chromosome
    # and every pair it is in out of both maps
    chroms = [f'chr{i}' for i in range(1, 8)]
    rows = []
    for k, (a, b) in enumerate(itertools.combinations(chroms, 2)):
        for s, f in (('wt_E1', 1.0), ('ko_E1', 1.10 + 0.03 * math.sin(k))):
            rows.append({'sample': s, 'chrom1': a, 'chrom2': b, 'oe': 0.8 + 0.01 * k * f, 'n_pixels': 100 + 7 * k})
    r = api.compare(table('pairs', rows), batches, value='oe', reference='wt', samples=['wt_E1', 'ko_E1'],
                    pair_by=('chrom1', 'chrom2'), weight='n_pixels', effect_kind='log2_ratio')
    x = r.paired['ko vs wt']

    def pooled(sample, leave=None):
        keep = [q for q in rows if q['sample'] == sample and leave not in (q['chrom1'], q['chrom2'])]
        return sum(q['oe'] * q['n_pixels'] for q in keep) / sum(q['n_pixels'] for q in keep)
    full = math.log2(pooled('ko_E1') / pooled('wt_E1'))
    left = [math.log2(pooled('ko_E1', c) / pooled('wt_E1', c)) for c in chroms]
    n, m = len(left), sum(left) / len(left)
    half = 2.446912 * math.sqrt((n - 1) / n * sum((v - m) ** 2 for v in left))     # t(0.975, 6)
    assert (x['n'], x['chromosomes']) == (21, 7) and close(x['change'], full), x
    assert abs(x['interval'][0] - (full - half)) < 1e-6 and abs(x['interval'][1] - (full + half)) < 1e-6, (x, full, half)
    assert close(x['left_out'][0], min(left)) and close(x['left_out'][1], max(left)), x
    assert x['interval_kind'] == 'delete-one-chromosome jackknife' and r.rows[0]['paired_by'] == 'chrom1, chrom2'
    each = {q['unit']: float(q['value']) for q in csv.DictReader(open(r.folder / 'units.tsv'), delimiter='\t')}
    assert close(each['wt_line'], pooled('wt_E1')), each

    # chromosomes spelled with and without chr in different samples are one chromosome
    for cols in (('chrom',), ('chrom1', 'chrom2')):
        rows = [{'sample': s, **{c: f'{prefix}{i}' for i, c in enumerate(cols, 1)}, 'score': v}
                for s, prefix, v in (('wt_E1', 'chr', 1.0), ('ko_E1', '', 2.0))]
        x = api.compare(table('alias', rows), batches, value='score', reference='wt',
                        pair_by=cols[0] if len(cols) == 1 else cols).paired['ko vs wt']
        assert x['n'] == 1 and close(x['change'], 1.0), x

    # batches, read on the rows before repeats are merged (a synthetic design; p by hand)
    def design(name, units, order=1):
        """units {sample: (condition, unit, batch or None)}, written in the given order"""
        items = list(units.items())[::order]
        return registry(name, {s: {'condition': c, 'unit': u, **({'batch': b} if b else {})} for s, (c, u, b) in items})

    def rows_by(result):
        return {(r['scope'], r['design']): r for r in result.rows}
    wt = {'w1': ('WT', 'w1', 'B1'), 'w2': ('WT', 'w2', 'B1'), 'w3': ('WT', 'w3', 'B2'), 'w4': ('WT', 'w4', 'B2'),
          'w5': ('WT', 'w5', 'B2')}
    vals = {'w1': 3.1, 'w2': 3.3, 'w3': 3.0, 'w4': 3.2, 'w5': 3.49, 'k1': 3.51, 'k2': 3.52}
    # one shared batch: the rank-sum inside B2 (3 vs 2) primary, every unit (5 vs 2) beside it, the batch not controlled
    r = api.compare(vals, design('one', {**wt, 'k1': ('KO', 'k1', 'B2'), 'k2': ('KO', 'k2', 'B2')}), reference='WT')
    row = primary(r)
    assert row['scope'] == 'stratum B2' and (row['n_reference'], row['n_condition']) == ('3', '2'), row
    assert close(row['p_greater'], 1 / 10) and close(row['p_floor_one_sided'], 1 / 10) and close(row['p_floor'], 2 / 10), row
    (beside,) = rows_of(r, 'all_units')
    assert str(beside['primary']).lower() == 'false' and beside.get('q_bh') in ('', None), beside
    assert close(beside['p_floor_one_sided'], 1 / 21) and close(beside['p_greater'], 1 / 21), beside
    assert beside['differs_by'] == 'reference units (batch B2 only, or every batch)', beside
    assert r.design['batches']['KO vs WT']['rule'] == 'one shared', r.design
    page = r.text
    assert 'KO vs WT: KO in batch B2 only, WT in B1, B2' in page, page
    assert 'KO vs WT, all units (5 vs 2), batch not controlled' in page and 'differs by reference units' in page, page
    # rows in another order: the same table
    again = api.compare(dict(reversed(list(vals.items()))),
                        design('one_reversed', {**wt, 'k1': ('KO', 'k1', 'B2'), 'k2': ('KO', 'k2', 'B2')}, -1),
                        reference='WT')
    assert again.path.read_text() == r.path.read_text()
    # a unit across batches: its B1 library stays out of the B2 comparison, whatever the order of the rows
    span = {**wt, 'w3b': ('WT', 'w3', 'B1'), 'k1': ('KO', 'k1', 'B2'), 'k2': ('KO', 'k2', 'B2')}
    for order in (1, -1):
        r = api.compare({**vals, 'w3b': 9.0}, design(f'span{order}', span, order), reference='WT')
        assert json.loads(primary(r)['values'])['reference'] == [3.0, 3.2, 3.49], primary(r)
        (beside,) = rows_of(r, 'all_units')
        assert sorted(json.loads(beside['values'])['reference']) == [3.1, 3.2, 3.3, 3.49, 6.0], beside
    # several shared batches: van Elteren over them, no batch fact
    r = api.compare({**vals, 'k3': 3.4}, design('two', {**wt, 'k1': ('KO', 'k1', 'B2'), 'k2': ('KO', 'k2', 'B2'),
                                                         'k3': ('KO', 'k3', 'B1')}), reference='WT')
    assert primary(r)['design'] == 'strata' and not rows_of(r, 'all_units') and not r.design['batches'], r.rows
    # no shared batch: no row is primary, the rows describe, a design problem; with no batch registered, none
    sep = {'w1': ('WT', 'w1', 'B1'), 'w2': ('WT', 'w2', 'B1'), 'w3': ('WT', 'w3', 'B1'),
           'k1': ('KO', 'k1', 'B2'), 'k2': ('KO', 'k2', 'B2'), 'k3': ('KO', 'k3', 'B2')}
    v = {'w1': 1.0, 'w2': 1.1, 'w3': 1.2, 'k1': 2.0, 'k2': 2.1, 'k3': 2.2}
    r = api.compare(v, design('zero', sep), reference='WT')
    assert not [x for x in r.rows if str(x.get('primary')).lower() == 'true'], r.rows
    assert all('descriptive' in x['test'] for x in r.rows) and r.design['batches']['KO vs WT']['rule'] == 'separated'
    (gate,) = [x for x in r.problems if x['object'] == 'batch and condition']
    assert gate['kind'] == 'design' and 'KO vs WT (KO in batch B2, WT in B1)' in gate['text'], gate
    r = api.compare(v, design('none', {s: (c, u, None) for s, (c, u, b) in sep.items()}), reference='WT')
    assert close(primary(r)['p_greater'], 1 / 20) and not r.design['batches'], r.rows
    assert not [x for x in r.problems if x['object'] == 'batch and condition'], r.problems
    # registered pairs, each pair split across the two batches: still no shared batch
    paired = registry('pairs_split', {**{f'w{i}': {'condition': 'WT', 'unit': f'd{i}', 'batch': 'B1'} for i in (1, 2, 3)},
                                      **{f'k{i}': {'condition': 'KO', 'unit': f'd{i}k', 'batch': 'B2',
                                                   'paired_control': f'w{i}'} for i in (1, 2, 3)}})
    r = api.compare(v, paired, reference='WT')
    assert not [x for x in r.rows if str(x.get('primary')).lower() == 'true'], r.rows
    assert [x for x in r.problems if x['object'] == 'batch and condition'], r.problems

# from draws: Monte Carlo, the floors those of the draws
r = st.rank_sum_samples([1, 2, 3, 4], [5, 6, 7, 8], exact_limit=10, B=99)
assert r['exact'] is False and close(r['p_floor_one_sided'], 1 / 100) and close(r['p_floor'], 2 / 100), r
assert close(r['p'], min(1.0, 2 * min(r['p_greater'], r['p_less']))), r
print('ok')

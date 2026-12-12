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
  and the rows in another order (the same table); units with libraries in two shared batches left out of the
  stratified test and named (never a third batch), every unit so the merged test; registered pairs controlling the
  batch only when both libraries lie in one (the pairs within one batch primary, every pair beside); batches registered
  for some units only (a fact naming them); a query reads p only from a primary row;
- conditions the registry orders (series time), three or more: the Jonckheere-Terpstra trend over units (inside the
  batches when each unit lies in one: the labels permuted inside each), each step and the largest step. The page wording is the core's
  (tests/test_compare_batches.py); here the rows and the facts."""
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
from hicrun.result import MeasureError
from hicrun.result import P_COLUMNS, compared_row, stratum_effects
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
    # The same rule applies to a decay measure, including equality with the spread on the log2 scale.
    decay = api.MeasureResult('decay_ratio', yaml.safe_load((SET / 'measures/decay_ratio.yaml').read_text()),
                              {}, {}, {}, root, batches)
    decay.values_path.write_text('sample\tshare_3\nwt_E1\t0.125\nwt_E2\t0.25\nko_E1\t0.25\nko_E2\t0.125\n')
    r = api.compare(decay, batches, value='share_3', reference='wt', effect_kind='log2_ratio')
    assert [p['object'] for p in r.problems if p['kind'] == 'validity'] == ['difference between batch'], r.problems
    assert '0 of 2 (all strata: 1 up, 1 down)' in r.text and 'fixed offset' not in r.text, r.text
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
        """units {sample: (condition, unit, batch or None[, paired control])}, written in the given order"""
        items = list(units.items())[::order]
        return registry(name, {s: {'condition': c, 'unit': u, **({'batch': b} if b else {}),
                                   **({'paired_control': pair[0]} if pair else {})} for s, (c, u, b, *pair) in items})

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
    facts = r.design['batches']['KO vs WT']
    assert (facts['rule'], facts['condition'], facts['reference'], facts['shared']) == \
        ('one shared', ['B2'], ['B1', 'B2'], ['B2']), facts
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
    assert gate['kind'] == 'design' and gate['items'] == ['KO vs WT'], gate
    # a query reads the effect of the first row and no p: no primary row is no test
    seen = compared_row(r, 'KO')
    assert seen['effect'] and not [k for k in P_COLUMNS if seen.get(k) not in ('', None)], seen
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

    # pairs across batches: every pair a block, the effect the within-batch difference, a pair across swapped only as
    # the batch counts of each side allow. Every K library in B2 at 90; two controls in B2 at 100, six in B1 at 0: the
    # six across all run B1 -> B2, so they stay fixed; the two within B2 flip: 4 assignments, -10, p 1/2, read 2 vs 8
    # (the units in B2). The sign-flip on the two within B2 and on all eight (+65, exact p 1/32) beside it; in either
    # order of the rows
    cross = {**{f'w{i}': ('W', f'w{i}', 'B2' if i < 2 else 'B1') for i in range(8)},
             **{f'k{i}': ('K', f'k{i}', 'B2', f'w{i}') for i in range(8)}}
    cv = {**{f'w{i}': 100.0 if i < 2 else 0.0 for i in range(8)}, **{f'k{i}': 90.0 for i in range(8)}}
    for order in (1, -1):
        r = api.compare(cv, design(f'cross{order}', cross, order), reference='W')
        row = primary(r)
        assert row['design'] == 'pairs_blocks' and row['n_matched_pairs'] == '8' and row['n_assignments'] == '4', row
        assert close(row['effect'], -10) and close(row['p'], 1 / 2), row
        assert (row['n_reference'], row['n_condition']) == ('2', '8') and '6 of them cannot swap' in row['note'], row
        (within,) = rows_of(r, 'pairs')
        assert close(within['effect'], -10) and str(within['primary']).lower() == 'false', within
        (every,) = rows_of(r, 'all_pairs')
        assert close(every['effect'], 65) and close(every['p'], 1 / 32) and every.get('q_bh') in ('', None), every
        assert every['differs_by'].startswith('pairs with their two libraries in different batch values'), every
        assert r.design['batches']['K vs W']['pairs_across'] == 6, r.design
    # the same with no condition effect and B1 1.0 lower (six pairs, three across and fixed): the three within B2 flip,
    # 8 assignments (+0.013, p 3/4, read 3 vs 6), not the six-pair sign-flip (+0.51, one-sided p 3/64) that reads the
    # batch
    null = {**{f'w{i}': ('WT', f'd{i}', 'B1' if i < 4 else 'B2') for i in range(1, 7)},
            **{f'k{i}': ('KO', f'd{i}k', 'B2', f'w{i}') for i in range(1, 7)}}
    nv = {'w1': 2.00, 'w2': 2.05, 'w3': 1.97, 'w4': 3.00, 'w5': 3.05, 'w6': 2.97,
          'k1': 3.02, 'k2': 3.02, 'k3': 3.02, 'k4': 3.05, 'k5': 3.02, 'k6': 2.99}
    r = api.compare(nv, design('null_pairs', null), reference='WT')
    row = primary(r)
    assert row['design'] == 'pairs_blocks' and close(row['p'], 3 / 4) and row['n_assignments'] == '8', row
    assert (row['n_reference'], row['n_condition']) == ('3', '6'), row
    (every,) = rows_of(r, 'all_pairs')
    assert close(every['p_greater'], 3 / 64) and str(every['primary']).lower() == 'false', every

    # a unit with libraries in both shared batches is one unit: left out of the stratified test and named, never a
    # third batch; w3 in B1 and B2 (and k5 too): van Elteren over 2 vs 4, both named, no scope B1+B2
    two = {'w1': ('WT', 'w1', 'B1'), 'w2': ('WT', 'w2', 'B2'), 'w3a': ('WT', 'w3', 'B1'), 'w3b': ('WT', 'w3', 'B2'),
           'k1': ('KO', 'k1', 'B1'), 'k2': ('KO', 'k2', 'B1'), 'k3': ('KO', 'k3', 'B2'), 'k4': ('KO', 'k4', 'B2'),
           'k5a': ('KO', 'k5', 'B1'), 'k5b': ('KO', 'k5', 'B2')}
    tv = {'w1': 1.0, 'w2': 1.1, 'w3a': 5.0, 'w3b': 5.2, 'k1': 2.0, 'k2': 2.1, 'k3': 2.2, 'k4': 2.3, 'k5a': 2.4,
          'k5b': 2.5}
    r = api.compare(tv, design('across', two), reference='WT')
    row = primary(r)
    assert row['design'] == 'strata' and (row['n_reference'], row['n_condition']) == ('2', '4'), row
    assert 'k5, w3' in row['note'] and not [x for x in r.rows if '+' in str(x['scope'])], r.rows
    assert r.design['batches']['KO vs WT']['across'] == ['k5', 'w3'], r.design
    # every reference unit across both batches, the condition units in one each: no stratified test is left, no row is
    # primary, every unit beside (the merged test is for every unit across, one cell line read with two enzymes)
    span = {**{f'w{i}{b}': ('W', f'w{i}', b) for b in ('B1', 'B2') for i in range(4)},
            **{f'k{i}': ('K', f'k{i}', 'B1' if i < 7 else 'B2') for i in range(8)}}
    sv = {**{f'w{i}{b}': 0.0 if b == 'B1' else 100.0 for b in ('B1', 'B2') for i in range(4)},
          **{f'k{i}': 1.0 if i < 7 else 101.0 for i in range(8)}}
    r = api.compare(sv, design('all_across', span), reference='W')
    assert not [x for x in r.rows if str(x.get('primary')).lower() == 'true'], r.rows
    assert r.design['batches']['K vs W']['across'] == [f'w{i}' for i in range(4)] and rows_of(r, 'all_units'), r.rows
    assert compared_row(r, 'K').get('p') is None, compared_row(r, 'K')

    # batches registered for some units only: the units with none named on their side, the test as the rest allow
    # (k3 without a batch, the others separated: every unit, 3 vs 3; w3 without one, the rest in B2: inside B2, 2 vs 2)
    part = {**sep, 'k3': ('KO', 'k3', None)}
    r = api.compare(v, design('part_sep', part), reference='WT')
    assert r.design['batches']['KO vs WT']['unregistered'] == {'condition': ['k3']}, r.design
    assert primary(r)['scope'] == 'all units', primary(r)
    part = {'w1': ('WT', 'w1', 'B2'), 'w2': ('WT', 'w2', 'B2'), 'w3': ('WT', 'w3', None),
            'k1': ('KO', 'k1', 'B2'), 'k2': ('KO', 'k2', 'B2')}
    r = api.compare({k: v[k] for k in part}, design('part_one', part), reference='WT')
    assert r.design['batches']['KO vs WT']['unregistered'] == {'reference': ['w3']}, r.design
    assert primary(r)['scope'] == 'stratum B2' and primary(r)['n_reference'] == '2', primary(r)

    # conditions the registry orders (series time): the trend over units, each step and the largest step
    # three stages of two units, no batch, rising: J at its maximum, the one arrangement of 6! / (2! 2! 2!) = 90
    stages = registry('stages', {f'{c}{i}': {'condition': c, 'replicate': i, 'stage_order': k}
                                 for k, c in enumerate(('A', 'B', 'C'), 1) for i in (1, 2)},
                      series={'by': 'line', 'time': 'stage_order'})
    r = api.compare({'A1': 1.0, 'A2': 1.2, 'B1': 2.0, 'B2': 2.3, 'C1': 5.0, 'C2': 5.5}, stages, reference='B')
    o = r.order
    assert o['levels'] == ['A', 'B', 'C'] and o['strata_field'] is None, o
    assert close(o['trend']['p_greater'], 1 / 90) and close(o['trend']['p_floor_one_sided'], 1 / 90), o['trend']
    assert close(o['trend']['p'], 2 / 90) and close(o['trend']['effect'], 1.0), o['trend']
    assert [x['step'] for x in o['steps']] == ['A to B', 'B to C'] and close(o['steps'][0]['effect'], 1.05), o['steps']
    assert close(o['steps'][1]['effect'], 3.1) and o['largest']['step'] == 'B to C' and not o['largest']['tied'], o
    # two batches holding the three stages once each: labels permuted inside each batch (3! x 3! = 36); S1 holds two
    # of its three pairs in order, S2 all three: P(J >= 5) = (1 + 2 + 2) / 36; the later step the larger in both
    rounds = registry('rounds', {f'{c}_{b}': {'condition': c, 'biological_unit': b, 'batch': b, 'stage_order': k}
                                 for k, c in enumerate(('P', 'Q', 'R'), 1) for b in ('S1', 'S2')},
                      series={'by': 'batch', 'time': 'stage_order'})
    vals = {'P_S1': 4.0, 'Q_S1': 3.0, 'R_S1': 20.0, 'P_S2': 2.0, 'Q_S2': 6.0, 'R_S2': 15.0}
    o = api.compare(vals, rounds, reference='P').order
    assert o['strata_field'] == 'batch' and close(o['trend']['p_greater'], 5 / 36), o
    assert close(o['trend']['p_floor_one_sided'], 1 / 36), o['trend']
    first, second = o['steps']
    assert close(first['by_stratum']['S1'], 3.0 - 4.0) and close(first['by_stratum']['S2'], 6.0 - 2.0), first
    assert close(second['by_stratum']['S1'], 20.0 - 3.0) and close(second['by_stratum']['S2'], 15.0 - 6.0), second
    # the overall step is the mean over batches: the estimate of the contrast of the two stages
    assert close(second['effect'], ((20.0 - 3.0) + (15.0 - 6.0)) / 2), second
    # on the log scale too (the mean of the batches' log2 ratios, not the log2 ratio of the pooled means)
    lg = api.compare(vals, rounds, reference='P', effect_kind='log2_ratio').order['steps']
    assert abs(lg[0]['effect'] - (np.log2(3.0 / 4.0) + np.log2(6.0 / 2.0)) / 2) < 1e-6, lg
    assert {k: o['largest'][k] for k in ('step', 'strata', 'of')} == {'step': 'Q to R', 'strata': 2, 'of': 2}, o
    # One registered pair and unmatched units. Sample sizes differ between strata. Compare the primary to
    # a least-squares fit with separate stratum intercepts, and each component to the fitted within-stratum
    # change on log2 values. The arithmetic-mean ratio has the opposite sign in S1.
    samples = {f'{c}{i}': {'condition': c, 'batch': 'S1' if i < 2 else 'S2', 'stage_order': k}
               for k, c in enumerate('ABC') for i in range(5)}
    samples['B0']['paired_control'] = 'A0'
    values = {f'{c}{i}': x for c, side in zip('ABC', ([4, 4, 1, 1, 1], [1, 9, 2, 2, 2], [2] * 5))
              for i, x in enumerate(side)}
    def check_paired_steps(name):
        ds = registry(name, samples, series={'by': 'batch', 'time': 'stage_order'})
        result = api.compare(values, ds, reference='A', effect_kind='log2_ratio')
        main = compared_row(result, 'B')
        design_matrix = [[i < 2, i >= 2, c == 'B'] for c in 'AB' for i in range(5)]
        logs = np.log2([values[f'{c}{i}'] for c in 'AB' for i in range(5)])
        fit = np.linalg.lstsq(design_matrix, logs, rcond=None)[0][-1]
        assert close(main['effect'], fit) and close(result.order['steps'][0]['effect'], fit), main
        by = stratum_effects(result, 'B')
        assert close(by['S1'], np.log2(3/4)) and close(by['S2'], 1), by
        assert result.order['steps'][0]['by_stratum'] == by
        assert 'mean log2 differences by stratum' in result.text
        return main['design']
    assert check_paired_steps('partial_steps') == 'pairs_blocks'
    for i in range(5):
        samples[f'B{i}']['paired_control'] = f'A{i}'
    assert check_paired_steps('complete_steps') == 'pairs'
    # Only the last level has S2. The paired step is still measured in S1.
    subset = {s: row for s, row in samples.items() if s.startswith('C') or row['batch'] == 'S1'}
    ds = registry('one_paired_batch', subset, series={'by': 'batch', 'time': 'stage_order'})
    step = api.compare({s: values[s] for s in subset}, ds, reference='A', effect_kind='log2_ratio').order['steps'][0]
    assert step['strata_missing'] == ['S2'] and close(step['by_stratum']['S1'], np.log2(3 / 4)), step

    # two conditions compared: no order
    assert api.compare({k: vals[k] for k in vals if not k.startswith('R')}, rounds, reference='P').order is None
    # one unit read at every stage (the same line at three time points), no batch: the labels are permuted inside each
    # unit only, 3! x 3! = 36 arrangements (not the 90 of six independent units): two-sided floor 2/36
    lines = registry('lines', {f'{c}_{u}': {'condition': c, 'biological_unit': u, 'stage_order': k}
                               for k, c in enumerate(('A', 'B', 'C'), 1) for u in ('u1', 'u2')},
                     series={'by': 'biological_unit', 'time': 'stage_order'})
    o = api.compare({'A_u1': 1.0, 'B_u1': 2.0, 'C_u1': 4.0, 'A_u2': 3.0, 'B_u2': 5.0, 'C_u2': 6.0}, lines,
                    reference='A').order
    assert 'within each unit' in o['trend']['test'] and close(o['trend']['p_floor_one_sided'], 1 / 36), o['trend']
    assert close(o['trend']['p'], 2 / 36), o['trend']
    # some units read at several stages and some at one: no permutation of that design, the steps descriptive
    mixed = registry('mixed', {**{f'{c}_u1': {'condition': c, 'biological_unit': 'u1', 'stage_order': k}
                                  for k, c in enumerate(('A', 'B', 'C'), 1)},
                               'A_v': {'condition': 'A', 'biological_unit': 'v', 'stage_order': 1}},
                     series={'by': 'biological_unit', 'time': 'stage_order'})
    o = api.compare({'A_u1': 1.0, 'B_u1': 2.0, 'C_u1': 4.0, 'A_v': 1.5}, mixed, reference='A').order
    assert o['trend']['test'] == 'no test' and 'several levels' in o['trend']['note'], o['trend']
    assert [x['effect'] is not None for x in o['steps']] == [True, True], o['steps']
    # a batch missing a stage: each step over the batches holding both of its stages, the missing batch named, never
    # the difference of all units (S2 holds A only at 100: A to B is +1 inside S1, not 2 - (1 + 100) / 2); two equal
    # steps are tied, not ordered by their names
    gap = registry('gap', {'A_1': {'condition': 'A', 'biological_unit': 'a1', 'batch': 'S1', 'stage_order': 1},
                           'B_1': {'condition': 'B', 'biological_unit': 'b1', 'batch': 'S1', 'stage_order': 2},
                           'C_1': {'condition': 'C', 'biological_unit': 'c1', 'batch': 'S1', 'stage_order': 3},
                           'A_2': {'condition': 'A', 'biological_unit': 'a2', 'batch': 'S2', 'stage_order': 1}},
                   series={'by': 'batch', 'time': 'stage_order'})
    o = api.compare({'A_1': 1.0, 'B_1': 2.0, 'C_1': 3.0, 'A_2': 100.0}, gap, reference='A').order
    assert [close(x['effect'], 1.0) for x in o['steps']] == [True, True], o['steps']
    assert [x['strata_missing'] for x in o['steps']] == [['S2'], ['S2']], o['steps']
    assert o['largest']['tied'] and o['largest']['steps'] == ['A to B', 'B to C'], o['largest']

def measured(ds, name, records, *, blocks=None, depths=None):
    folder = root / name
    folder.mkdir()
    def write(path, rows):
        with path.open('w') as handle:
            writer = csv.DictWriter(handle, list(rows[0]), delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)

    names = list(records[0])
    write(folder / 'values.tsv', records)
    spec = {'summary': {'table': 'summary', 'columns': names},
            'outputs': {'summary': {'id_columns': ['category']}},
            'readings': {'main': {'column': 'score'}}}
    jobs = {}
    if 'other' in names:
        spec['readings']['beside'] = [{'column': 'other', 'differs_by': 'its background',
                                        'where': {'category': 'A*'}, 'fork': 'which background is needed'}]
    if blocks:
        spec['readings']['main']['by_chromosome'] = {
            'table': 'blocks', 'keys': ['chrom1', 'chrom2'], 'numerator': ['within', 'n_within'],
            'denominator': ['outside', 'n_outside']}
        for sample, rows in blocks.items():
            path = folder / f'{sample}.tsv'
            write(path, rows)
            jobs[sample] = JobResult(sample, folder, {'blocks': str(path)}, {}, {}, [], 0, False)
    return api.MeasureResult(name, spec, {}, {}, jobs, folder, ds, depth=depths or {})


with patch.object(api, 'run_job', in_current_image):
    ds = registry('row_keys', {f'{c}{i}': {'condition': c, 'biological_unit': f'{c}{i}'}
                               for c in ('WT', 'KO') for i in range(3)})
    records = [{'sample': f'{c}{i}', 'category': key,
                'score': i + (3 if key == 'A1' and c == 'KO' else 0),
                'other': i + (3 if c == 'WT' else 0)}
               for key in ('A1', 'B2') for c in ('WT', 'KO') for i in range(3)]
    result = measured(ds, 'keyed', records, depths={'WT0': {'trans_share_nuclear': '0.042', 'total_contacts': '950',
                                                            'cis_contacts': '910'},
                                                    'KO2': {'total_contacts': '795', 'cis_contacts': '720'}})
    before = len(calls)
    out = api.compare(result, ds, reference='WT')
    assert len(calls) == before + 1, calls[before:]
    a, b = (out.by_key[(('category', key),)] for key in ('A1', 'B2'))
    assert a.rows[0]['row_key'] and b.rows[0]['row_key'], out.rows
    assert close(primary(a)['p'], .1) and close(primary(a)['q_bh'], .2), a.rows
    assert close(primary(b)['p'], 1.) and close(primary(b)['q_bh'], 1.), b.rows
    assert len(out.forks) == 1 and close(primary(next(iter(a.beside.values())))['effect'], -3), out.forks
    assert not next(iter(b.beside.values())).rows, b.beside
    assert out.depth == {'WT0': .042}
    assert 'WT0 total 950, cis 910, trans share 0.042' in out.text and 'KO2 total 795, cis 720' in out.text
    pick = api.compare(result, ds, reference='WT', where={'category': 'A*'})
    assert primary(pick)['effect'] == primary(a)['effect'] and close(primary(pick)['q_bh'], .1), pick.rows
    # A missing condition at one key leaves the other comparisons usable.
    sparse = [r for r in records if r['category'] != 'B2' or r['sample'].startswith('WT')]
    out = api.compare(measured(ds, 'missing_key', sparse), ds, reference='WT')
    assert out.by_key[(('category', 'A1'),)].rows and not out.by_key[(('category', 'B2'),)].rows

    # Seven keys fit, but their two contrasts would take fourteen page rows.
    many_ds = registry('many_keys', {c: {'condition': c} for c in ('WT', 'KO', 'B')})
    many = measured(many_ds, 'page_keys', [{'sample': c, 'category': str(key), 'score': key + 1.0}
                                           for key in range(7) for c in ('WT', 'KO', 'B')])
    before = len(calls)
    try:
        api.compare(many, many_ds, reference='WT')
    except MeasureError as exc:
        message = str(exc)
        call = message.split('`')[1]
        assert 'where=' in call and 'category' in message
    else:
        raise AssertionError('excess comparison rows started a job')
    assert len(calls) == before
    import hicrun as hic
    recovered = eval(call, {'hic': hic, 'result': many, 'ds': many_ds})
    assert {r['contrast'] for r in recovered.rows} == {'KO vs WT', 'B vs WT'}

    # Different block sizes make the mean of per-chromosome ratios a different quantity.
    ds = registry('chromosome_blocks', {c: {'condition': c} for c in ('WT', 'KO')})
    blocks = {
        c: [{'category': 'cis', 'chrom1': f'chr{i}', 'chrom2': f'chr{i}', 'within': x, 'n_within': n,
             'outside': d, 'n_outside': d}
            for i, (x, n, d) in enumerate(zip(sums, [1, 3, 1], [3, 2, 2]), 1)]
        for c, sums in {'WT': [2, 8, 0], 'KO': [4, 18, 3]}.items()}
    result = measured(ds, 'chromosome_reading', [{'sample': 'WT', 'category': 'cis', 'score': 2.},
                                                {'sample': 'KO', 'category': 'cis', 'score': 5.}], blocks=blocks)
    out = api.compare(result, ds, reference='WT')
    (summary,) = out.chromosome_ranges.values()
    assert close(summary['full'], float(compared_row(out, 'KO')['effect'])), (summary, out.rows)
    assert close(summary['low'], 2.5) and close(summary['high'], 3.25), summary
    result.values_path.write_text(result.values_path.read_text().replace('KO\tcis\t5.0', 'KO\tcis\t6.0'))
    assert not api.compare(result, ds, reference='WT').chromosome_ranges

# from draws: Monte Carlo, the floors those of the draws
r = st.rank_sum_samples([1, 2, 3, 4], [5, 6, 7, 8], exact_limit=10, B=99)
assert r['exact'] is False and close(r['p_floor_one_sided'], 1 / 100) and close(r['p_floor'], 2 / 100), r
assert close(r['p'], min(1.0, 2 * min(r['p_greater'], r['p_less']))), r
print('ok')

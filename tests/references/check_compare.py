"""compare (recipes/compare.py through hicrun.api.compare), each p computed by hand:
- small n: both one-sided p-values and the two-sided one, each with the floor the design allows, exact or from draws,
  unpaired and paired apart; two units a side is a test (each value beside it), one unit a side is none; with no
  biological unit registered each library counts as one unit;
- design options: within-stratum effects (technical strata give no p; >= 3 batches give the exact sign-flip), level=
  (compare on a registry field)."""
import json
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

# from draws: Monte Carlo, the floors those of the draws
r = st.rank_sum_samples([1, 2, 3, 4], [5, 6, 7, 8], exact_limit=10, B=99)
assert r['exact'] is False and close(r['p_floor_one_sided'], 1 / 100) and close(r['p_floor'], 2 / 100), r
assert close(r['p'], min(1.0, 2 * min(r['p_greater'], r['p_less']))), r
print('ok')

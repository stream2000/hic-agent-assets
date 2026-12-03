"""compare at small n: both one-sided p-values and the two-sided one, each with the floor the design allows, exact or
from draws, unpaired and paired apart; two units a side is a test (each value beside it), one unit a side is none."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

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


def registry(name, samples):
    path = root / f'{name}.yaml'
    path.write_text(yaml.safe_dump({'samples': samples}))
    return Dataset(name, path)


def primary(result):
    (row,) = [r for r in result.rows if str(r.get('primary')).lower() == 'true']
    return row


close = lambda a, b: abs(float(a) - b) < 1e-5 * max(1.0, b)
with patch.object(api, 'run_job', in_current_image):
    # 2 vs 2, the condition's two units above both reference units: one-sided 1/6, two-sided 1/3, each its floor
    ds = registry('two', {f'{c}{i}': {'condition': c, 'replicate': i} for c in ('WT', 'KO') for i in (1, 2)})
    row = primary(api.compare({'WT1': 1.0, 'WT2': 1.2, 'KO1': 2.0, 'KO2': 2.5}, ds, reference='WT'))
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

# from draws: Monte Carlo, the floors those of the draws
r = st.rank_sum_samples([1, 2, 3, 4], [5, 6, 7, 8], exact_limit=10, B=99)
assert r['exact'] is False and close(r['p_floor_one_sided'], 1 / 100) and close(r['p_floor'], 2 / 100), r
assert close(r['p'], min(1.0, 2 * min(r['p_greater'], r['p_less']))), r

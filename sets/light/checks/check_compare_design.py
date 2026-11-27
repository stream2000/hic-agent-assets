"""compare's design options: within-stratum effects (technical strata give no p; >= 3 batches give the exact sign-flip),
level= (compare on a registry field), and the 2 x 2 interaction against a brute-force enumeration."""
import itertools
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from _fixture import LIGHT, job
from hicrun import api
from hicrun.data import Dataset
from hicrun.run import JobResult

root = Path(sys.argv[1])
os.environ['HICRUN_WORK'] = str(root / 'work')
os.environ['HICRUN_ASSETS'] = str(LIGHT)
calls = []


def in_current_image(measure, label, recipe, inputs, params, refs, **kwargs):
    folder = root / f'compare-job-{len(calls)}'
    calls.append(folder)
    result = job(folder, recipe, inputs, params, refs)
    return JobResult(label, folder, result['tables'], result['files'], result['facts'], result['notes'], 0., False)


def registry(name, samples):
    path = root / f'{name}.yaml'
    path.write_text(yaml.safe_dump({'samples': samples, 'series': {'by': 'batch', 'time': 'minutes'}}))
    return Dataset(name, path)


def rows_of(result, design):
    return [r for r in result.rows if r.get('design') == design]


with patch.object(api, 'run_job', in_current_image):
    # one unit per side, two enzyme batches: per-stratum effects, technical strata, no p
    ds = registry('enzymes', {f'{c}_{e}': {'condition': c, 'biological_unit': f'{c}_line', 'batch': e}
                              for c in ('WT', 'KO') for e in ('E1', 'E2')})
    r = api.compare({'WT_E1': 1.0, 'WT_E2': 2.0, 'KO_E1': 0.5, 'KO_E2': 1.7}, ds, reference='WT')
    each = {x['scope']: float(x['effect']) for x in rows_of(r, 'stratum_effect')}
    assert each == {'stratum E1': -0.5, 'stratum E2': -0.3}, each
    (w,) = rows_of(r, 'within_stratum')
    assert abs(float(w['effect']) + 0.4) < 1e-9 and w['p'] in ('', None) and 'technical' in w['test'], w
    assert 'within_stratum' in r.card()
    # time course: condition names carry the batch; level= and within= give one effect per batch, exact sign-flip
    samples = {}
    for b in ('b1', 'b2', 'b3'):
        samples[f'{b}_0'] = {'condition': f'G2_{b}', 'batch': b, 'minutes': 0}
        samples[f'{b}_30'] = {'condition': f'30_{b}', 'batch': b, 'minutes': 30}
    ds = registry('series', samples)
    vals = {'b1_0': 1.0, 'b1_30': 0.4, 'b2_0': 2.0, 'b2_30': 1.1, 'b3_0': 1.5, 'b3_30': 1.2}
    r = api.compare(vals, ds, reference='G2_b1', level='minutes', within='series')
    (w,) = rows_of(r, 'within_stratum')
    assert w['contrast'] == '30 vs 0' and str(w['primary']).lower() == 'true', w
    assert abs(float(w['effect']) - np.mean([-0.6, -0.9, -0.3])) < 1e-6 and float(w['p']) == 0.25 == float(w['p_floor'])
    # 2 x 2 interaction against brute force (3 units per cell)
    cells = {'WT': [1.0, 1.1, 0.9], 'A': [1.5, 1.6, 1.4], 'B': [2.0, 2.2, 2.1], 'AB': [2.1, 2.4, 2.0]}
    ds = registry('factorial', {f'{c}{i}': {'condition': c, 'replicate': i} for c, v in cells.items() for i in range(3)})
    vals = {f'{c}{i}': x for c, v in cells.items() for i, x in enumerate(v)}
    r = api.compare(vals, ds, reference='WT', factors={'a': ['A', 'AB'], 'b': ['B', 'AB']})
    (it,) = rows_of(r, 'interaction')
    assert len(rows_of(r, 'simple_effect')) == 2


def splits(base, alt):
    pool = base + alt
    for idx in itertools.combinations(range(len(pool)), len(alt)):
        yield np.mean([pool[i] for i in idx]) - np.mean([pool[i] for i in range(len(pool)) if i not in idx])


obs = (np.mean(cells['AB']) - np.mean(cells['B'])) - (np.mean(cells['A']) - np.mean(cells['WT']))
T = np.array([d1 - d0 for d1 in splits(cells['B'], cells['AB']) for d0 in splits(cells['WT'], cells['A'])])
p = min(1.0, 2 * min(np.mean(T >= obs - 1e-12), np.mean(T <= obs + 1e-12)))
assert abs(float(it['effect']) - obs) < 1e-6 and abs(float(it['p']) - p) < 1e-5, (it, obs, p)
assert abs(float(it['p_floor']) - 2 / 400) < 1e-9 and json.loads(it['cell_n']) == {'WT': 3, 'A': 3, 'B': 3, 'AB': 3}

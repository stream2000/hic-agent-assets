"""The public compare card states what the units count for an unannotated replicate design."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

import yaml
from _fixture import LIGHT, job
from hicrun import api
from hicrun.data import Dataset
from hicrun.run import JobResult

root = Path(sys.argv[1])
os.environ['HICRUN_WORK'] = str(root / 'work')
os.environ['HICRUN_ASSETS'] = str(LIGHT)
registry = root / 'samples.yaml'
registry.write_text(yaml.safe_dump({'samples': {
    'a1': {'condition': 'A', 'replicate': 1}, 'a2': {'condition': 'A', 'replicate': 2},
    'b1': {'condition': 'B', 'replicate': 1}, 'b2': {'condition': 'B', 'replicate': 2},
}}))
ds = Dataset('fixture', registry)


def in_current_image(measure, label, recipe, inputs, params, refs, **kwargs):
    folder = root / 'compare-job'
    result = job(folder, recipe, inputs, params, refs)
    return JobResult(label, folder, result['tables'], result['files'], result['facts'], result['notes'], 0., False)


with patch.object(api, 'run_job', in_current_image):
    result = api.compare({'a1': 1, 'a2': 3, 'b1': 2, 'b2': 4}, ds, reference='A')
assert all(len(units) == 2 for units in result.design['units'].values())
lines = result.card().splitlines()
assert any(line.startswith('Units:') and 'A' in line and 'B' in line and '2 libraries' in line for line in lines[:8])

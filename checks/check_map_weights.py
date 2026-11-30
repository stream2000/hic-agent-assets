"""map_weights: usable converged weights are read as stored (no file); an unconverged cis-only weight is recovered
once into map.cool (cis-only, converged); raw and Juicer columns are not checked."""
import sys
from pathlib import Path

import cooler
import numpy as np

from _fixture import job, set_attrs, toy
from _hic import weight_attrs

root = Path(sys.argv[1])
good = toy(root / 'good.cool', chroms=('chr1', 'chr2'))
set_attrs(good, converged=True, cis_only=False, ignore_diags=1)
bad = toy(root / 'bad.cool', chroms=('chr1', 'chr2'))
set_attrs(bad, converged=np.array([True, False]), cis_only=True, ignore_diags=1, min_nnz=0)
params = {'resolution': 1000, 'weight': 'weight', 'chroms': 'all', 'scope': 'stored'}

result = job(root / 'job-good', 'map_weights.py', {'map': good.uri}, params)
assert result['facts']['recovered'] is False and not result.get('files'), result['facts']
assert result['facts']['weight_scope'] == 'genome-wide'

result = job(root / 'job-bad', 'map_weights.py', {'map': bad.uri}, params)
facts = result['facts']
assert facts['recovered'] and facts['weight_scope'] == 'cis-only', facts
out = cooler.Cooler(result['files']['cool'])
attrs = weight_attrs(out)
assert attrs['cis_only'] and np.all(attrs['converged']), attrs
assert np.isfinite(out.bins()[:]['weight']).any()
assert len(facts['recovery']['attempts']) == 1, facts['recovery']['attempts']   # one raised-cap fit, not 200 then 1000

result = job(root / 'job-forced', 'map_weights.py', {'map': good.uri}, dict(params, scope='cis-only'))
assert result['facts']['recovered'] and result['facts']['weight_scope'] == 'cis-only'

result = job(root / 'job-juicer', 'map_weights.py', {'map': good.uri}, dict(params, weight='juicer_kr_mult'))
assert result['facts']['checked'] is False and not result.get('files')
print('map_weights ok')

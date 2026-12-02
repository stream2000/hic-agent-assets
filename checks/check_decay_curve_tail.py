"""decay_curve's P(s) maxima stop at the tail start (half the N50 of the chosen chromosomes): a maximum past it reads
contacts between the two ends of a chromosome, so it is left out of the per-sample values and a row whose only maxima
lie there says why (empty by definition, no fork between the counts); a curve with no maximum stays a value not found;
peak_range set reads them. tail_start is the one decay_slope cuts its ranges at."""
import importlib

import numpy as np
import pandas as pd

import _fixture  # noqa: F401  (puts the recipes on the path)
import _decay as D

curve = importlib.import_module('decay_curve')
slope = importlib.import_module('decay_slope')
assert slope.tail_start is D.tail_start and D.tail_start([171e6]) == 85.5e6

cap = 65e6
ps_max = pd.DataFrame({'counts': ['balanced', 'raw', 'raw', 'balanced'],
                       'peak_bp': [1.32e8, 1.42e8, 5.8e6, 6.0e6], 'prominence_over_noise': [1.7, 5.4, 3.2, 2.1],
                       'step_share': [0.0, 0.0, 0.0, 0.0]})
ps_max['past_tail_start'] = ps_max.peak_bp.gt(cap)
# only maxima past the tail start: empty, with the reason
end = curve.ps_max_summary(ps_max.iloc[:2], 'raw', 0.01, cap)
assert np.isnan(end['ps_max_raw_bp']) and end['ps_max_raw_why_empty'].startswith(
    'its 1 local maxima lie past the tail start 65000000 bp'), end
# a maximum before it is read, the one past it left out
both = curve.ps_max_summary(ps_max, 'raw', 0.01, cap)
assert both['ps_max_raw_bp'] == 5.8e6 and both['ps_max_raw_why_empty'] == '', both
# no maximum at all: a value not found (no reason)
none = curve.ps_max_summary(ps_max.iloc[:0].assign(past_tail_start=pd.Series(dtype=bool)), 'raw', 0.01, cap)
assert np.isnan(none['ps_max_raw_bp']) and none['ps_max_raw_why_empty'] == '', none
# peak_range set by the caller: nothing is cut
free = curve.ps_max_summary(ps_max.iloc[:2], 'raw', 0.01, cap, capped=False)
assert free['ps_max_raw_bp'] == 1.42e8 and free['ps_max_raw_why_empty'] == '', free
print('decay_curve P(s) maxima stop at the tail start ok')

"""decay_curve's deriv_max_below_1mb_*: the slope maximum below 1 Mb that stands highest above the noise, whatever a
more prominent maximum past 1 Mb (which deriv_max_* names), and the reason when there is none."""
import importlib

import numpy as np
import pandas as pd

import _fixture  # noqa: F401  (puts the recipes on the path)

curve = importlib.import_module('decay_curve')
maxima = pd.DataFrame({'peak_bp': [1.2e5, 1.7e5, 1.2e7], 'prominence_over_noise': [2.2, 3.4, 8.6]})
supported = pd.DataFrame({'distance_bp': [3e4, 1e5, 1e6, 1e7]})
top = curve.top_maximum(maxima, 'deriv_max', 'peak_bp')
below = curve.below_maximum(maxima, supported)
assert top == {'deriv_max_bp': 1.2e7, 'deriv_max_prominence_over_noise': 8.6}, top
assert below == {'deriv_max_below_1mb_bp': 1.7e5, 'deriv_max_below_1mb_prominence_over_noise': 3.4,
                 'deriv_below_1mb_why_empty': ''}, below
none = curve.below_maximum(maxima.iloc[2:], pd.DataFrame({'distance_bp': [1.1e6, 1e7]}))
assert np.isnan(none['deriv_max_below_1mb_bp']), none
assert none['deriv_below_1mb_why_empty'] == ('no local maximum of the slope below 1000000 bp: the slope starts at '
                                             '1100000 bp and has 1 local maxima in the search range, all past it'), none
print('decay_curve slope maximum below 1 Mb ok')

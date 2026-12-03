"""subcompartment_states: the missing-contact cutoff is measured on the weighted columns only. A column with no weight
(all undefined: a centromere, a gap) is not a column without contacts, while a weighted column with a zero cell is.
On a toy trans rectangle row 1 has two zero cells in eight weighted columns (0.25 missing: kept), though over all ten
columns it would be 0.4 (dropped); row 2 has three zeros (0.375: dropped); row 3 has no weight."""
import numpy as np

import _fixture  # noqa: F401  (puts the recipes on the path)
from subcompartments import preprocess

rng = np.random.default_rng(0)
raw = rng.uniform(1, 5, size=(4, 10)).astype(np.float32)
raw[:, 8:] = np.nan                  # two columns without a weight
raw[3] = np.nan                      # a row without a weight
raw[0, 0] = 0                        # 1 of 8 weighted cells zero
raw[1, [0, 1]] = 0                   # 2 of 8
raw[2, [0, 1, 2]] = 0                # 3 of 8
_, rows, columns, d = preprocess(raw, 0.3, 0.5, 0)
assert rows.tolist() == [True, True, False, False], rows
assert not columns[8:].any(), columns
assert d['fraction_retained'] == 0.5 and d['n_bins_retained'] == 2, d
print('ok')

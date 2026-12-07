"""Loop recovery rechecks selection on the maps it reads, including different loops chosen by each map."""
import sys
from pathlib import Path

import pandas as pd

from _fixture import job, parameters, result_table
from _selection import attach

root = Path(sys.argv[1])
samples = ['base', 'drug', 'washout']
# Every map contributes the same number of loops, but on different positions.
summary = [dict(sample=sample, condition=sample, center_oe=value, n_eligible=3)
           for sample, value in zip(samples, [3, 1, 2])]
attach(summary, dict(enumerate(samples)), samples, {}, [], keep_pattern=True)
input_table = root / 'strength.tsv'
pd.DataFrame(summary).to_csv(input_table, sep='\t', index=False)
p = parameters('loop_recovery', reference='base', treated='drug', recovery=['washout'])
res = job(root / 'recovery', 'loop_recovery.py', {'values': str(input_table)}, p)
assert result_table(res, 'range').selected_on_read_mixed.tolist() == [1]
recovery = result_table(res, 'summary')
assert recovery.recovered_fraction.isna().all()
assert recovery.recovered_fraction_on_selecting_maps.tolist() == [1, 0, 0.5]

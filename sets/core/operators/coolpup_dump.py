"""Runs inside the CustardPy image (python of its coolpuppy): writes a coolpuppy .clpy pileup as plain text, the
pileup matrix (no header) and a one-line JSON of the counts. Not imported by the engine."""
import json
import sys

import numpy as np
from coolpuppy.lib.io import load_pileup_df

clpy, matrix, info = sys.argv[1:4]
frame = load_pileup_df(clpy)
if len(frame) != 1:
    raise SystemExit(f'expected one pileup in {clpy}, found {len(frame)}')
row = frame.iloc[0]
data = np.asarray(row['data'], dtype=float)
# coolpuppy 1.1.0 gives 0 (not NaN) in the pixels of the masked near-diagonal band (ignore_diags); an average O/E of
# exactly 0 over many windows does not occur otherwise, so these pixels are written as NaN and left out of every mean.
data[data == 0] = np.nan
np.savetxt(matrix, data, fmt='%.9g')
with open(info, 'w') as handle:
    json.dump({'n': int(row['n']), 'shape': list(np.asarray(row['data']).shape)}, handle)

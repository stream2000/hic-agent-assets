"""Use the leading eigenvector by default even when another tracks GC better."""
import sys
from pathlib import Path

import numpy as np
from _fixture import compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool')
gc = root / 'gc.parquet'
base = compartment(root / 'unphased', clr, view='chrom')
track = result_table(base, 'e1')
reference = gc_table(gc, clr)
reference['GC'] = track.E2_raw.rank(pct=True)
reference.to_parquet(gc, index=False)
default = compartment(root / 'default', clr, {'gc': gc}, view='chrom')
alternative = compartment(root / 'alternative', clr, {'gc': gc}, view='chrom', axis='gc')
assert default['facts']['regions'][0]['chosen'] == 'E1'
assert alternative['facts']['regions'][0]['chosen'] == 'E2'
np.testing.assert_allclose(result_table(default, 'e1').E1, result_table(default, 'e1').E1_raw)

print('ok')

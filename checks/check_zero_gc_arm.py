"""Keep a covered arm and leave an arm without sequence missing."""
import sys
from pathlib import Path

import numpy as np
from _fixture import BIN, compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool')
gc, arms = root / 'gc.parquet', root / 'arms.tsv'
reference = gc_table(gc, clr)
reference.loc[reference.start < 12 * BIN, 'GC'] = np.nan
reference.to_parquet(gc, index=False)
arms.write_text('chrom\tstart\tend\tname\nchr1\t0\t12000\tchr1_p\nchr1\t12000\t24000\tchr1_q\n')
result = compartment(root / 'job', clr, {'gc': gc, 'arms': arms}, view='arms')   # per arm (the default is whole chromosomes)
track = result_table(result, 'e1')
assert result['facts']['regions_without_gc'] == ['chr1_p']
assert track.loc[track.start < 12000, 'E1'].isna().all()
assert track.loc[track.start >= 12000, 'E1'].notna().any()

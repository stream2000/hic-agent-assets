"""Rebalance missing, all-NaN or failed stored weights in a copy of a cool or mcool layer."""
import hashlib
import sys
from pathlib import Path

import cooler
import numpy as np
from _fixture import compartment, result_table, set_attrs, toy
from _hic import weight_attrs

root = Path(sys.argv[1])
maps = {'missing': toy(root / 'missing.cool', weight=None), 'nan': toy(root / 'nan.cool', weight=np.nan),
        'failed': toy(root / 'failed.cool')}
set_attrs(maps['nan'], ignore_diags=1, max_iters=6, min_nnz=0)
set_attrs(maps['failed'], converged=False, ignore_diags=1)
uri = str(root / 'map.mcool') + '::/resolutions/1000'
cooler.fileops.cp(maps['nan'].uri, uri)
maps['mcool'] = cooler.Cooler(uri)
for case, clr in maps.items():
    original = Path(clr.filename)
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    result = compartment(root / case, clr, view='chrom')
    recovery = result['facts']['weight_recovery']
    assert recovery['used'] and result_table(result, 'e1').E1_raw.notna().any()
    assert any('Rebalanced' in note for note in result['notes'])
    assert hashlib.sha256(original.read_bytes()).hexdigest() == before
    if case in ('nan', 'mcool'):
        assert recovery['settings']['max_iters'] == 6
        assert weight_attrs(cooler.Cooler(recovery['path']))['ignore_diags'] == 1

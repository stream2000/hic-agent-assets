"""Use the leading eigenvector by default even when another tracks GC better; keep the signed eigenvalues (as cooltools
eigs_cis returns them) and leave a vector whose eigenvalue is not positive out of every axis choice: on the toy map E2
has a negative eigenvalue, so axis=gc never takes it however well it follows GC, and takes E3 (positive) when GC
follows E3."""
import sys
from pathlib import Path

import cooltools
import numpy as np
import pandas as pd
from _fixture import BIN, N, compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool')
gc = root / 'gc.parquet'
base = compartment(root / 'unphased', clr, view='chrom')
track = result_table(base, 'e1')
lams = base['facts']['regions'][0]['eigvals']
# the standard tool's eigenvalues, signed
view = pd.DataFrame({'chrom': ['chr1'], 'start': [0], 'end': [N * BIN], 'name': ['chr1']})
np.random.seed(42)
ref, _ = cooltools.eigs_cis(clr, view_df=view, n_eigs=3, clr_weight_name='weight', ignore_diags=2,
                            clip_percentile=99.9, sort_metric=None)
np.testing.assert_allclose([lams[f'E{k}'] for k in (1, 2, 3)], ref[['eigval1', 'eigval2', 'eigval3']].iloc[0])
assert lams['E1'] > 0 and lams['E2'] < 0 < lams['E3'], lams
assert base['facts']['regions'][0]['candidates'] == ['E1', 'E3']

for vec, expect in (('E3', 'E3'), ('E2', None)):
    reference = gc_table(gc, clr)
    reference['GC'] = track[f'{vec}_raw'].rank(pct=True)
    reference.to_parquet(gc, index=False)
    default = compartment(root / f'default_{vec}', clr, {'gc': gc}, view='chrom')
    alternative = compartment(root / f'alternative_{vec}', clr, {'gc': gc}, view='chrom', axis='gc')
    assert default['facts']['regions'][0]['chosen'] == 'E1'
    np.testing.assert_allclose(result_table(default, 'e1').E1, result_table(default, 'e1').E1_raw)
    got = alternative['facts']['regions'][0]
    if expect:
        assert got['chosen'] == expect, got
    else:                     # GC follows E2 best, but E2 has a negative eigenvalue: never the axis, nor the best vector
        assert got['chosen'] != 'E2' and got['best_gc_vector'] != 'E2', got
        axes = result_table(alternative, 'axes').iloc[0]
        assert abs(axes.gc_rho_E2) > abs(axes.gc_rho_E1) and abs(axes.gc_rho_E2) > abs(axes.gc_rho_E3), axes
        assert axes.best_gc_vector != 'E2', axes

print('ok')

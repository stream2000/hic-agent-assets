"""Flag an ICE-failed chromosome and report both versions of cheap aggregate readings."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from _fixture import BIN, N, compartment, gc_table, job, parameters, result_table, set_attrs, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'chr2'))
flags = [True, False]
set_attrs(clr, cis_only=True, converged=flags, max_iters=1)


def same_weights(work, nproc, store=False, store_name='weight', **kwargs):
    # Isolate the reporting path from the numerical tolerance of the fixture: the toy map's own weights, stored on the
    # balanced copy as cooler balance stores them.
    with clr.open('r') as source:
        weights, attrs = source['bins/weight'][:], dict(source['bins/weight'].attrs)
    if store:
        with work.open('r+') as dest:
            if store_name in dest['bins']:
                del dest['bins'][store_name]
            dest['bins'].create_dataset(store_name, data=weights).attrs.update(attrs)
    return weights, {'converged': np.array(flags)}


with patch('_hic.balance_with', same_weights):
    gc_table(root / 'gc.parquet', clr)
    result = compartment(root / 'e1', clr, refs={'gc': str(root / 'gc.parquet')}, view='chrom')
    track = result_table(result, 'e1')
    summary = result_table(result, 'summary').iloc[0]
    assert result['facts']['ice_nonconverged_chromosomes'] == ['chr2']
    assert track.ice_nonconverged.eq(track.chrom.eq('chr2')).all()
    assert summary.bins_with_E1 == 2 * N and summary.bins_with_E1_excluding_nonconverged == N
    assert any('chr2' in note and 'ICE convergence' in note for note in result['notes'])
    classes = root / 'classes.tsv'
    track.assign(E1=np.where((track.start // BIN) % 6 < 3, 1, -1)).to_csv(classes, sep='\t', index=False)
    p = parameters('ab_contact_ratio', chroms='all', min_partners=2)
    ratio = job(root / 'ab', 'ab_ratio.py', {'map': clr.uri, 'classes': classes}, p)
    rows = result_table(ratio, 'ab_ratio')
    levels = result_table(ratio, 'summary').iloc[0]
    assert rows.ice_nonconverged.eq(rows.chrom.eq('chr2')).all()
    assert levels.A_bins_excluding_nonconverged > 0 and levels.A_bins == 2 * levels.A_bins_excluding_nonconverged
    np.testing.assert_allclose(levels.segregation, levels.segregation_excluding_nonconverged)

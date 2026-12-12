"""Verify window pairs against independent condition means, including missing OCI and missing signal."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
signal = root / 'signal.bedGraph'
signal.write_text(''.join(f'chr1\t{i * 100}\t{i * 100 + 100}\t{v}\n' for i, v in enumerate([4, 2, 3, 1])))
tracks = []
for label, condition, values in [('r1', 'ref', [1, 2, 3, 4, 5]), ('r2', 'ref', [3, 4, 5, 6, 7]),
                                 ('a', 'A', [3, 5, 7, 9, 11]), ('b', 'B', [5, 4, np.nan, 3, 2])]:
    path = root / f'{label}.tsv'
    pd.DataFrame(dict(chrom='chr1', start=np.arange(5) * 100, end=np.arange(1, 6) * 100, ratio=values,
                      raw_ratio=np.array(values) * 10)).to_csv(path, sep='\t', index=False)
    tracks.append(dict(label=label, group=condition, path=str(path)))
p = parameters('oci_feature_association', reference_condition='ref', bootstrap_reps=0, null_draws=0)
res = job(root, 'oci_association.py', dict(tracks=tracks, features={'signal': signal}), p)
pairs = result_table(res, 'paired')
assert set(result_table(res, 'by_sample')['sample']) == {'r1', 'r2', 'a', 'b'}
assert len(pairs) == 14
for row in result_table(res, 'associations').itertuples():
    data = pairs[(pairs.condition == row.condition) & (pairs.x == row.x)]
    assert len(data) == row.n
    delta = np.array([1, 2, 3, 4] if row.condition == 'A' else [3, 1, -2])
    feature = [4, 2, 3, 1] if row.condition == 'A' else [4, 2, 1]
    np.testing.assert_allclose(data.feature_value, feature)
    np.testing.assert_allclose(data.delta, delta * (10 if row.x == 'raw_oci_change' else 1))
    np.testing.assert_allclose(row.spearman, spearmanr(feature, delta)[0])

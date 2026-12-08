"""replicate_reproducibility runs 3DChromatin_ReplicateQC on synthetic maps and reads its files back: a map against its
own copy scores 1 on GenomeDISCO, HiC-Spector and QuASAR-Rep, a map with other domains scores below that, every pair
and chromosome has a row, and QuASAR-QC has one value per map and chromosome."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
BIN, N = 10_000, 200


def synthetic(path, seed, period):
    r = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
    pix = []
    for k in range(2):
        for i in range(N):
            for j in range(i, min(N, i + 120)):
                lam = 300.0 / (1 + j - i) * (2.0 if (i // period) == (j // period) else 1.0)
                pix.append((k * N + i, k * N + j, int(r.poisson(lam)) + 1))
    cooler.create_cooler(str(path), bins, pd.DataFrame(pix, columns=['bin1_id', 'bin2_id', 'count']))
    return str(path)


a = synthetic(root / 'a.cool', 1, 25)
maps = [{'label': 'A', 'path': a, 'group': 'x'}, {'label': 'A2', 'path': a, 'group': 'x'},
        {'label': 'B', 'path': synthetic(root / 'b.cool', 2, 60), 'group': 'y'}]
p = parameters('replicate_reproducibility', resolution=BIN, chroms='all')
res = job(root / 'rqc', 'replicate_reproducibility.py', {'maps': maps}, p, nproc=2)
s = result_table(res, 'scores')
assert len(s) == 3 * 3, s                               # 3 pairs x (chr1, chr2, ALL)
cols = ['genomedisco', 'hic_spector', 'quasar_rep']
same = s.loc[(s.sample_a == 'A') & (s.sample_b == 'A2')]
assert np.allclose(same[cols].to_numpy(dtype=float), 1.0, atol=1e-3), same
other = s.loc[(s.sample_a == 'A') & (s.sample_b == 'B')]
assert (other[cols].to_numpy(dtype=float) < 1.0 - 1e-3).all(), other
q = result_table(res, 'quality')
assert set(q['sample']) == {'A', 'A2', 'B'} and q.quasar_qc.notna().all() and len(q) == 9, q
assert q.loc[q['sample'].eq('A')].quasar_qc.tolist() == q.loc[q['sample'].eq('A2')].quasar_qc.tolist()
summ = result_table(res, 'summary')
assert len(summ) == 3 and summ.depth_ratio.ge(1).all()
print('ok')

"""replicate_scc on the job's cores: the chromosomes are scored in a process pool and the equal-depth draws are made
in one (one map a worker). The tables (scc.tsv, draws.tsv) are the same, bit for bit, as on one core."""
# image: hicagent-assets
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, job, parameters, poisson_map


def main(root):
    rng = np.random.default_rng(7)
    sizes = {'chr1': 40 * BIN, 'chr2': 30 * BIN, 'chr3': 20 * BIN}
    maps = []
    for label, depth in (('a', 30), ('b', 18), ('c', 24)):
        clr = poisson_map(root / f'{label}.cool', sizes,
                          lambda i, j, same, d=depth: d * (same * 3 + 0.1) * (1 + (i % 6 < 3)) / (1 + abs(j - i)), rng)
        cooler.balance_cooler(clr, store=True, mad_max=5, min_nnz=2, ignore_diags=1, max_iters=500)
        maps.append({'label': label, 'path': clr.uri})
    params = parameters('replicate_scc', resolution=BIN, chroms='all', h=1, max_dist=6 * BIN)
    tables = {}
    for nproc in (1, 3):
        result = job(root / f'scc-{nproc}', 'replicate_scc.py', {'maps': maps}, params, nproc=nproc)
        assert result['facts']['processes'] == nproc, result['facts']
        tables[nproc] = {name: Path(path).read_bytes() for name, path in result['tables'].items()}
    assert set(tables[1]) == {'scc', 'draws'}, tables[1].keys()
    assert tables[1] == tables[3], 'replicate_scc tables depend on the cores'
    scc = pd.read_csv(Path(root / 'scc-1' / 'out' / 'scc.tsv'), sep='\t')
    assert set(scc.branch) == {'main', 'depth'} and scc.scc.notna().all(), scc
    print('replicate_scc on three processes writes the tables of one process')


if __name__ == '__main__':      # the pools start fresh interpreters that import this file
    main(Path(sys.argv[1]))

"""library_batches on the job's cores: the maps are read in a process pool (one map a worker). Its tables are the
same, bit for bit, as on one core."""
import sys
from pathlib import Path

import numpy as np

from _fixture import BIN, job, parameters, poisson_map


def main(root):
    rng = np.random.default_rng(5)
    sizes = {'chr1': 40 * BIN, 'chr2': 30 * BIN}
    maps = []
    for label, group, cis in (('s0', 'A', 3), ('s1', 'A', 3), ('s2', 'B', 1), ('s3', 'B', 1)):
        clr = poisson_map(root / f'{label}.cool', sizes, lambda i, j, same, c=cis: 9 * (same * c + 0.2) / (1 + abs(j - i)),
                          rng)
        maps.append({'label': label, 'path': clr.uri, 'group': group})
    params = parameters('library_batches', resolution=BIN, distance_edges=[2000, 5000, 10000], long_range_bp=3000)
    tables = {}
    for nproc in (1, 3):
        result = job(root / f'lb-{nproc}', 'library_batches.py', {'maps': maps}, params, nproc=nproc)
        tables[nproc] = {name: Path(path).read_bytes() for name, path in result['tables'].items()}
    assert 'samples' in tables[1] and tables[1] == tables[3], 'library_batches tables depend on the cores'
    print('library_batches on three processes writes the tables of one process')


if __name__ == '__main__':      # the pool starts fresh interpreters that import this file
    main(Path(sys.argv[1]))

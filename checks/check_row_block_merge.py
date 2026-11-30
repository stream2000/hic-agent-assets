"""The row-block merge sums the same pixels as cooler.merge_coolers (cis and trans), at any process count."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, N
import _hic  # noqa: E402  (after _fixture, which puts the recipes on the path)


def main():
    root = Path(sys.argv[1])
    chroms = pd.Series({'chr1': N * BIN, 'chr2': N * BIN})
    bins = cooler.binnify(chroms, BIN)
    rng = np.random.default_rng(1)
    paths = []
    for k in range(3):
        i, j = np.triu_indices(2 * N)
        keep = rng.random(len(i)) < 0.6
        pixels = pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep], 'count': rng.integers(1, 50, keep.sum())})
        path = root / f'm{k}.cool'
        cooler.create_cooler(str(path), bins.assign(weight=1.0), pixels, dtypes={'count': np.int32})
        paths.append(str(path))
    inputs = [({'label': str(k), 'path': p}, cooler.Cooler(p)) for k, p in enumerate(paths)]
    cooler.merge_coolers(str(root / 'reference.cool'), paths, mergebuf=1000, dtypes={'count': 'int64'})
    expected = cooler.Cooler(str(root / 'reference.cool')).pixels()[:]
    _hic.MERGE_BLOCK_PIXELS = 50          # many small blocks (the workers keep the default; blocks are made here)
    for nproc in (1, 2):
        out = root / f'rows-{nproc}.cool'
        _hic._merge_parallel(inputs, out, nproc)
        got = cooler.Cooler(str(out)).pixels()[:]
        assert got[['bin1_id', 'bin2_id']].equals(expected[['bin1_id', 'bin2_id']])
        assert np.array_equal(got['count'].to_numpy(), expected['count'].to_numpy())
        assert got['count'].dtype == np.int32
    uri, facts, _ = _hic.pool_maps([m for m, _ in inputs], root / 'pool.cool', max_iters=5, nproc=2,
                                   initialize_from_members=True)
    assert facts['merge_tool'] == 'row blocks', facts['merge_tool']
    assert cooler.Cooler(uri).info['sum'] == int(expected['count'].sum())
    # a member whose file records no 'sum' (hic2cool writes none) pools the same way: the total is counted
    import h5py
    with h5py.File(paths[0], 'r+') as h5:
        del h5.attrs['sum']
    inputs = [({'label': str(k), 'path': p}, cooler.Cooler(p)) for k, p in enumerate(paths)]
    assert inputs[0][1].info.get('sum') is None
    uri, facts, _ = _hic.pool_maps([m for m, _ in inputs], root / 'pool-nosum.cool', max_iters=5, nproc=2,
                                   initialize_from_members=True)
    assert cooler.Cooler(uri).info['sum'] == int(expected['count'].sum()), facts


if __name__ == '__main__':
    main()

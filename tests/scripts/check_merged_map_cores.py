"""A condition's merged replicates without equal_depth (_maps.merged_map in contact_map, contact_map_ratio and
contact_correlation_map) keep their genome-wide ICE fit, balanced like the members: a genome-wide weight of a bin
depends on every chromosome, so that fit is the region's values. It runs on the job's cores (cooler's balancing passes
on a process pool) and gives the same weights, bit for bit, as on one core; a cis-only fit stays on one core."""
import sys
from pathlib import Path

import cooler
import numpy as np

from _fixture import poisson_map
import _maps as M


def main(root):
    rng = np.random.default_rng(11)
    sizes = {'chr1': 40_000, 'chr2': 30_000}
    members = []
    for label, depth in (('G1', 15), ('G2', 8)):
        clr = poisson_map(root / f'{label}.cool', sizes, lambda i, j, same: depth * (same * 3 + 0.2) / (1 + abs(j - i)),
                          rng)
        cooler.balance_cooler(clr, store=True, mad_max=3, min_nnz=2, ignore_diags=1, max_iters=500)
        members.append({'label': label, 'group': 'G', 'path': clr.uri})
    weights = []
    for nproc in (1, 3):
        uri, how, balance = M.merged_map(members, root / f'merged-{nproc}.cool', nproc=nproc)
        assert balance['balance_params'].get('cis_only') is False and how.endswith('rebalanced like them'), balance
        weights.append(cooler.Cooler(uri).bins()[:]['weight'].to_numpy())
    assert np.array_equal(weights[0], weights[1], equal_nan=True), "the merged map's weights depend on the cores"
    print('a merged map balanced genome-wide on three processes has the same weights as on one')


if __name__ == '__main__':      # the balancing pool starts fresh interpreters that import this file
    main(Path(sys.argv[1]))

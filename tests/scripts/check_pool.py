"""Pooled maps (_hic.pool_maps):
- the row-block merge sums the same pixels as cooler.merge_coolers (cis and trans), at one and two processes, and a
  member whose file records no 'sum' (hic2cool writes none) pools the same way;
- cis-only members with an array of per-chromosome convergence flags pool with one flag per chromosome;
- ICE initialized from the members' converged weights in the pool's scope reaches the cold-start solution;
- members whose chromosome lists differ are pooled over the chromosomes they share (and the chosen ones; a chosen one a
  member lacks stops the pool), names are not mapped (members spelled chr1 and 1 share no chromosome and stop the
  pool), and the restricted copies are removed; with equal_groups, groups of unequal depth are thinned to the same cis contacts;
- balance=False (loop_calls caller hiccups) sums the same raw counts and writes no weight; the default balances."""
import sys
from pathlib import Path

import cooler
import h5py
import numpy as np
import pandas as pd

from _fixture import BIN, N, set_attrs, toy
import _hic
from _hic import pool_maps, weight_attrs


def row_blocks(root):
    bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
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
    members = [m for m, _ in inputs]
    uri, facts, _ = pool_maps(members, root / 'pool.cool', max_iters=5, nproc=2, initialize_from_members=True)
    assert facts['merge_tool'] == 'row blocks', facts['merge_tool']
    assert cooler.Cooler(uri).info['sum'] == int(expected['count'].sum())
    with h5py.File(paths[0], 'r+') as h5:
        del h5.attrs['sum']
    assert cooler.Cooler(paths[0]).info.get('sum') is None
    uri, facts, _ = pool_maps(members, root / 'pool-nosum.cool', max_iters=5, nproc=2, initialize_from_members=True)
    assert cooler.Cooler(uri).info['sum'] == int(expected['count'].sum()), facts


def convergence_flags(root):
    chroms = ('chr1', 'chr2')
    a, b = toy(root / 'a.cool', chroms), toy(root / 'b.cool', chroms)
    for clr in (a, b):
        set_attrs(clr, cis_only=True, converged=[True, False], min_nnz=0)
    uri, facts, _ = pool_maps([{'label': 'a', 'path': a.uri}, {'label': 'b', 'path': b.uri}], root / 'pool.cool',
                              max_iters=1)
    flags = weight_attrs(cooler.Cooler(uri))['converged']
    assert len(flags) == 2 and facts['converged'] is all(flags)
    assert facts['nonconverged_chromosomes'] == [c for c, ok in zip(chroms, flags) if not ok]


def initial_weights(root):
    def integer_map(label, scale):
        raw = toy(root / f'{label}-raw.cool', ('chr1', 'chr2'), scale=scale)
        path = root / f'{label}.cool'
        trans = pd.DataFrame({'bin1_id': [0, 1, 2], 'bin2_id': [25, 26, 27], 'count': [20, 30, 60]})
        pixels = pd.concat([raw.pixels()[:], trans], ignore_index=True).sort_values(['bin1_id', 'bin2_id'])
        cooler.create_cooler(str(path), raw.bins()[:], pixels, dtypes={'count': 'int32'})
        return cooler.Cooler(str(path))

    a, b, c = [integer_map(label, i) for i, label in enumerate('abc', start=1)]
    for clr, cis in [(a, True), (b, True), (c, False)]:
        cooler.balance_cooler(clr, cis_only=cis, store=True)
    members = [{'label': label, 'path': clr.uri} for label, clr in zip('abc', (a, b, c))]
    cold, cold_facts, _ = pool_maps(members, root / 'cold.cool')
    warm, warm_facts, _ = pool_maps(members, root / 'warm.cool', initialize_from_members=True)
    assert warm_facts['initial_weight_members'] == ['a', 'b']
    assert cold_facts['converged'] and warm_facts['converged']
    assert warm_facts['balance_params']['cis_only'] and warm_facts['balance_pixels'] == 'cis only'
    np.testing.assert_array_equal(cooler.Cooler(warm).pixels()[:], cooler.Cooler(cold).pixels()[:])
    np.testing.assert_allclose(cooler.Cooler(warm).bins()[:].weight, cooler.Cooler(cold).bins()[:].weight, rtol=.003)


def shared_chroms(root):
    a = toy(root / 'a.cool', ('chr1', 'chr2', 'chrM'))
    b = toy(root / 'b.cool', ('chr1', 'chr2', 'chr9'), scale=2)
    for clr in (a, b):
        set_attrs(clr, cis_only=True, converged=[True, True, False], min_nnz=0, ignore_diags=0)
    members = [{'label': 'a', 'path': a.uri}, {'label': 'b', 'path': b.uri}]

    def cis_sum(clr, chrom):
        m = clr.matrix(balance=False).fetch(chrom)
        return int(m.sum() - np.trace(m))

    uri, _, _ = pool_maps(members, root / 'pool.cool', max_iters=1)
    pool = cooler.Cooler(uri)
    assert list(pool.chromnames) == ['chr1', 'chr2'], pool.chromnames
    for chrom in ('chr1', 'chr2'):
        assert cis_sum(pool, chrom) == cis_sum(a, chrom) + cis_sum(b, chrom)
    assert len(weight_attrs(pool)['converged']) == 2
    uri, _, _ = pool_maps(members, root / 'chosen.cool', max_iters=1, chroms=['chr2'])
    assert list(cooler.Cooler(uri).chromnames) == ['chr2']
    try:
        pool_maps(members, root / 'bad.cool', max_iters=1, chroms=['chr1', 'chrM'])
    except ValueError as error:
        assert 'chrM' in str(error)
    else:
        raise AssertionError('a chosen chromosome one member lacks must stop the pool')
    assert not list(root.glob('pool-*')), 'the restricted copies are removed'

    bare = toy(root / 'bare.cool', ('1', '2', 'M'), scale=3)
    set_attrs(bare, cis_only=True, converged=[True, True, False], min_nnz=0, ignore_diags=0)
    try:        # names are not mapped: chr1 and 1 are two chromosomes, so these members share none
        pool_maps([members[0], {'label': 'bare', 'path': bare.uri}], root / 'mixed.cool', max_iters=1)
    except ValueError as error:
        assert 'share no chromosome' in str(error), error
    else:
        raise AssertionError('members spelled chr1 and 1 must not pool')
    assert not list(root.glob('pool-*')), 'the restricted copies are removed'

    # group x has one extra chromosome but the groups have equal cis depth in the common scope; a deeper y is thinned
    x = toy(root / 'x.cool', ('chr1', 'chrX'), scale=24)
    for scale in (24, 96):
        y = toy(root / f'y{scale}.cool', ('chr1',), scale=scale)
        grouped = [{'label': 'x', 'path': x.uri, 'group': 'x'}, {'label': 'y', 'path': y.uri, 'group': 'y'}]
        uri, facts, _ = pool_maps(grouped, root / f'equal{scale}.cool', max_iters=1, equal_groups=True, chroms='all')
        pooled = cooler.Cooler(uri)
        assert list(pooled.chromnames) == ['chr1']
        eq = facts['equal_groups']
        assert eq['groups']['x']['thinning'] == 1 and eq['groups']['y']['thinning'] == 24 / scale, eq
        after = eq['cis_contacts_after']
        assert abs(after['y'] - after['x']) < (4 * np.sqrt(after['x']) if scale > 24 else 1), eq
        assert pooled.matrix(balance=False, as_pixels=True).fetch('chr1')['count'].sum() == sum(after.values()), eq
        assert not list(root.glob('equal-*')) and not list(root.glob('pool-*'))
    # the thinned members are drawn side by side on the job's processes, each with its own seed: the serial maps
    y2 = toy(root / 'y2.cool', ('chr1',), scale=48)
    grouped = [{'label': 'x', 'path': x.uri, 'group': 'x'}, {'label': 'y', 'path': y.uri, 'group': 'y'},
               {'label': 'y2', 'path': y2.uri, 'group': 'y'}]
    runs = [pool_maps(grouped, root / f'equal-n{n}.cool', max_iters=1, equal_groups=True, chroms='all', nproc=n)
            for n in (1, 3)]
    serial, side = (cooler.Cooler(uri).pixels()[:] for uri, _, _ in runs)
    assert serial.equals(side) and runs[0][1]['equal_groups'] == runs[1][1]['equal_groups'], runs[1][1]


def unbalanced(root):
    a, b = toy(root / 'a.cool', ('chr1', 'chr2')), toy(root / 'b.cool', ('chr1', 'chr2'), scale=2)
    for clr in (a, b):
        set_attrs(clr, cis_only=True, converged=[True, True], min_nnz=0)
    members = [{'label': 'a', 'path': a.uri}, {'label': 'b', 'path': b.uri}]
    raw, facts, notes = pool_maps(members, root / 'raw.cool', initialize_from_members=True, balance=False)
    ice, ice_facts, _ = pool_maps(members, root / 'ice.cool', max_iters=5, initialize_from_members=True)
    assert facts['balanced'] is False and 'converged' not in facts and any('not balanced' in n for n in notes), facts
    assert 'weight' not in cooler.Cooler(raw).bins().columns
    assert 'weight' in cooler.Cooler(ice).bins().columns and 'converged' in ice_facts
    np.testing.assert_array_equal(cooler.Cooler(raw).pixels()[:], cooler.Cooler(ice).pixels()[:])


if __name__ == '__main__':      # nproc 2 spawns workers that import this file
    root = Path(sys.argv[1])
    for step in (row_blocks, convergence_flags, initial_weights, shared_chroms, unbalanced):
        folder = root / step.__name__
        folder.mkdir()
        step(folder)
    print('ok')

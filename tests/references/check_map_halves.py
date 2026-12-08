"""map_halves: the two halves add up to the source's cis counts pixel by pixel and hold about half each; the same seed
gives the same halves byte for byte (and compartment_split_half, which calls _split.halves too, splits on the same
halves); each half is balanced as the source's weight records (cis-only, the source's filters: cooler balance
--cis-only with those settings gives the same weights); a map with no weight column is refused.
(Moved from check_split_half.py; the compartment checks stay there.)"""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import gc_table, job, parameters, set_attrs, toy
from _hic import balance_with, weight_attrs
from _selection import same_map


def pixels(clr, chrom):
    return clr.matrix(balance=False, as_pixels=True).fetch(chrom).set_index(['bin1_id', 'bin2_id'])['count']


def main():
    root = Path(sys.argv[1])
    chroms = ('chr1', 'chr2', 'chr3')
    src = toy(root / 'src.cool', chroms=chroms, scale=40)
    set_attrs(src, converged=True, cis_only=False, ignore_diags=1, min_nnz=0, mad_max=0)
    p = parameters('map_halves', chroms='all', resolution=1000)
    assert p['seed'] == 0 and p['weight'] == 'weight', p
    res = job(root / 'split', 'map_halves.py', {'map': src.uri}, p)
    table = pd.read_csv(res['tables']['halves'], sep='\t')
    by_chrom = pd.read_csv(res['tables']['by_chrom'], sep='\t').set_index('chrom')
    h1_label, h2_label = table.half
    assert all(not set(label) & set(':,/') for label in table.half), table
    assert same_map('map', h1_label) and not same_map(h1_label, h2_label), table
    # <sample>_half1@<split> (no label in a test job: map); the split is the seed, resolution and chromosomes hashed
    import hashlib, json  # noqa: E401
    split = hashlib.sha256(json.dumps({'seed': 0, 'resolution': 1000, 'chroms': list(chroms)}).encode()).hexdigest()[:8]
    assert list(table.half) == [f'map_half1@{split}', f'map_half2@{split}'] and res['facts']['split'] == split, table
    h1, h2 = (cooler.Cooler(res['files'][f'half{i}']) for i in (1, 2))
    for chrom in chroms:
        s = pixels(src, chrom)
        total = pixels(h1, chrom).add(pixels(h2, chrom), fill_value=0).reindex(s.index, fill_value=0)
        assert (total.values == s.values).all(), chrom
        row = by_chrom.loc[chrom]
        assert row.source == s.sum() and row.half1 + row.half2 == row.source, row
        assert 0.45 < row.half1 / row.source < 0.55, row
    assert h1.info['sum'] + h2.info['sum'] == by_chrom.source.sum()
    assert list(table.contacts) == [by_chrom.half1.sum(), by_chrom.half2.sum()], table
    # the same seed: the same bytes of every pixel and weight; compartment_split_half splits on the same halves
    again = job(root / 'again', 'map_halves.py', {'map': src.uri}, p)
    gc_table(root / 'gc.parquet', src)
    sh = job(root / 'sh', 'split_half.py', {'map': src.uri},
             parameters('compartment_split_half', chroms='all', resolution=1000, n_groups=4, corner_fraction=0.25),
             {'gc': str(root / 'gc.parquet')})
    for other in (again, sh):
        for i in (1, 2):
            a, b = cooler.Cooler(res['files'][f'half{i}']), cooler.Cooler(other['files'][f'half{i}'])
            assert a.pixels()[:].equals(b.pixels()[:]) and a.bins()[:].equals(b.bins()[:]), (other, i)
    other_seed = job(root / 'seed1', 'map_halves.py', {'map': src.uri}, dict(p, seed=1))
    assert not cooler.Cooler(other_seed['files']['half1']).pixels()[:].equals(h1.pixels()[:])
    assert other_seed['facts']['split'] != res['facts']['split']      # another seed: another split, named apart
    # each half balanced as the source's weight records: cis-only, the source's ignore_diags / min_nnz / mad_max, and
    # cooler's own cis-only fit with those settings gives the same weights
    source = weight_attrs(src)
    for half in (h1, h2):
        attrs = weight_attrs(half)
        assert attrs['cis_only'], attrs
        for key in ('ignore_diags', 'min_nnz', 'mad_max'):
            assert attrs[key] == source[key], (key, attrs, source)
        want, _ = balance_with(half, 1, cis_only=True, ignore_diags=source['ignore_diags'], min_nnz=source['min_nnz'],
                               mad_max=source['mad_max'], store=False)
        np.testing.assert_allclose(half.bins()[:]['weight'].to_numpy(), want, rtol=1e-9, equal_nan=True)
    # a map with no weight column has no balancing to repeat: refused
    bare = toy(root / 'bare.cool', chroms=chroms, weight=None)
    try:
        job(root / 'bare', 'map_halves.py', {'map': bare.uri}, p)
    except ValueError as error:
        assert 'cannot be split into read halves' in str(error), error
    else:
        raise AssertionError('a map with no weight column was split')
    print('map_halves ok')


if __name__ == '__main__':
    main()

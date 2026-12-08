"""Synthetic maps and job files for the image checks."""
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import cooler
import h5py
import numpy as np
import pandas as pd
import yaml

SET = Path(__file__).resolve().parents[2]
RECIPES = SET / 'recipes'
sys.path.insert(0, str(RECIPES))
BIN = 1_000
N = 24


def toy(path, chroms=('chr1',), weight=1., *, scale=1, sparse_chrom=None):
    bins = cooler.binnify(pd.Series({c: N * BIN for c in chroms}), BIN)
    if weight is not None:
        bins['weight'] = weight
    pixels = []
    for k, c in enumerate(chroms):
        for i in range(N):
            for j in range(i + (12 if c == sparse_chrom else 0), N):
                counts = 9 + ((i % 6 < 3) == (j % 6 < 3)) * 5 + (i + j) % 7
                pixels.append((k * N + i, k * N + j, counts * scale))
    pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(path), bins, pixels, dtypes={'count': pixels['count'].dtype})
    return cooler.Cooler(str(path))


def poisson_map(path, sizes, rate, rng, *, weight=None, cis_only=False, add=0, binsize=BIN):
    """A cooler of Poisson counts on the upper triangle: rate(i, j, same) of the bin ids (numpy arrays; same: the two bins
    on one chromosome), plus `add`; zero counts are left out. sizes: {chrom: length}; weight: a value or an array."""
    bins = cooler.binnify(pd.Series(sizes), binsize)
    if weight is not None:
        bins['weight'] = weight
    i, j = np.triu_indices(len(bins))
    chrom = pd.factorize(bins.chrom)[0]
    same = chrom[i] == chrom[j]
    if cis_only:
        i, j, same = i[same], j[same], same[same]
    counts = rng.poisson(rate(i, j, same)) + add
    keep = counts > 0
    pixels = pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep], 'count': counts[keep]})
    cooler.create_cooler(str(path), bins, pixels)
    return cooler.Cooler(str(path))


def set_attrs(clr, **attrs):
    with h5py.File(clr.filename, 'r+') as h5:
        for key, value in attrs.items():
            h5[clr.root]['bins/weight'].attrs[key] = value


def parameters(measure, **overrides):
    spec = yaml.safe_load((SET / 'measures' / f'{measure}.yaml').read_text())
    return {**{key: item.get('default') for key, item in spec['parameters'].items()}, **overrides}


def job(root, recipe, inputs, params, refs=None, nproc=1, **fields):
    """Run `recipe` on a job.json of these inputs and params; `fields`: more job fields (input_chroms ...)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / 'tmp'
    tmp.mkdir(exist_ok=True)
    path = root / 'job.json'
    payload = {'inputs': inputs, 'params': params, 'references': refs or {}, 'tmp': tmp, 'out_dir': root / 'out',
               'result': root / 'result.json', 'nproc': nproc, **fields}
    path.write_text(json.dumps(payload, default=str))
    with patch.object(sys, 'argv', [str(RECIPES / recipe), str(path)]):
        runpy.run_path(str(RECIPES / recipe), run_name='__main__')
    return json.loads((root / 'result.json').read_text())


def compartment(root, clr, refs=None, genes=None, **overrides):
    options = {'chroms': 'all', 'resolution': BIN, **overrides}
    p = parameters('compartment_eigenvector', **options)
    return job(root, 'e1.py', {'map': clr.uri, 'genes': genes}, p, refs)


def result_table(result, name):
    return pd.read_csv(result['tables'][name], sep='\t')


def gc_table(path, clr, names=None):
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    bins['chrom'] = bins.chrom.astype(str).replace(names or {})
    bins['GC'] = (bins.start // BIN % 6) / 5.
    bins.to_parquet(path, index=False)
    return bins


def query_result(name, folder, results, **records):
    """hic.QueryResult for a query run on stubbed steps: the runtime's own QueryResult with the query's records, checked
    (page.check_keys: one key a record, every reading a fork names given) and rendered (page.page, RESULT.md) by the
    core's _page_findings, as a real call is; the steps are stubs, so none is given. `.declared` keeps the records as
    the query gave them (after the call `.forks` holds the forks on the page)."""
    from hicrun import api
    out = api.QueryResult(name, Path(folder), results, **records)
    out.declared = {k: (list(v) if isinstance(v, list) else v) for k, v in records.items()}
    api._page_findings(out, [])
    return out


def page_of(readings, forks=(), gates=()):
    """The records of one part of a query (a records function called alone) made into a query's page the same way:
    the QueryResult (`.text` the page, `.forks` the forks on it)."""
    import tempfile
    return query_result('part', tempfile.mkdtemp(), {}, gates=list(gates), readings=list(readings), forks=list(forks))

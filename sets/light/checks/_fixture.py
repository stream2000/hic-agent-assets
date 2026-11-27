"""Synthetic maps and job files for the light image checks."""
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

LIGHT = Path(__file__).resolve().parents[1]
RECIPES = LIGHT / 'recipes'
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


def set_attrs(clr, **attrs):
    with h5py.File(clr.filename, 'r+') as h5:
        for key, value in attrs.items():
            h5[clr.root]['bins/weight'].attrs[key] = value


def parameters(measure, **overrides):
    spec = yaml.safe_load((LIGHT / 'measures' / f'{measure}.yaml').read_text())
    return {**{key: item.get('default') for key, item in spec['parameters'].items()}, **overrides}


def job(root, recipe, inputs, params, refs=None, nproc=1):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / 'tmp'
    tmp.mkdir(exist_ok=True)
    path = root / 'job.json'
    payload = {'inputs': inputs, 'params': params, 'references': refs or {}, 'tmp': tmp, 'out_dir': root / 'out',
               'result': root / 'result.json', 'nproc': nproc}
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

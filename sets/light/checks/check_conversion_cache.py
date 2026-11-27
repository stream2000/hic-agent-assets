"""Same-named inputs get different cache keys and convert concurrently without collisions."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cooler

from _fixture import BIN, LIGHT, RECIPES, toy
from hic_to_cool import HICTK, convert
from hicrun.run import job_key

root = Path(sys.argv[1])
os.environ['HICRUN_ASSETS'] = str(LIGHT)


def convert_one(number):
    folder = root / str(number)
    folder.mkdir()
    raw = toy(folder / 'source.cool', scale=number)
    hic = folder / 'same.hic'
    subprocess.run([HICTK, 'convert', '-r', str(BIN), raw.uri, str(hic)], check=True, capture_output=True)
    key, _ = job_key(RECIPES / 'hic_to_cool.py', 'custardpy-3.6.1', {'hic': str(hic)},
                     {'resolution': BIN, 'normalization': 'raw'}, {})
    cache = root / key
    cache.mkdir()
    out = cache / 'converted.cool'
    convert(str(hic), BIN, out, str(cache))
    return key, cooler.Cooler(str(out)).info['sum'], raw.info['sum']


with ThreadPoolExecutor(2) as pool:
    a, b = pool.map(convert_one, (1, 2))
assert a[0] != b[0]
assert a[1] == a[2] and b[1] == b[2] == 2 * a[1]

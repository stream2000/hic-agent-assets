"""A .hic converted to a cooler (hic_to_cool):
- two inputs of the same file name convert side by side into their own folders, each with its own contacts;
- a failed read-back is retried once with the same hictk flags and the diagnostics of both attempts are kept; a
  truncated .hic fails with both attempts' stderr;
- a genome-wide ICE that fails is retried per chromosome (cis-only), which gives the stored weight."""
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cooler

from _fixture import BIN, job, toy
from _hic import balance_with
from hic_to_cool import HICTK, convert

root = Path(sys.argv[1])


def to_hic(raw, hic):
    subprocess.run([HICTK, 'convert', '-r', str(BIN), raw.uri, str(hic)], check=True, capture_output=True)
    return hic


def convert_one(number):
    folder = root / f'same-name-{number}'
    folder.mkdir()
    raw = toy(folder / 'source.cool', scale=number)
    hic = to_hic(raw, folder / 'same.hic')
    out = folder / 'converted.cool'
    convert(str(hic), BIN, out, str(folder))
    return cooler.Cooler(str(out)).info['sum'], raw.info['sum']


with ThreadPoolExecutor(2) as pool:
    a, b = pool.map(convert_one, (1, 2))
assert a[0] == a[1] and b[0] == b[1] == 2 * a[0], (a, b)

# read-back retried once
raw = toy(root / 'source.cool', ('chr1', 'chr2'))
hic = to_hic(raw, root / 'source.hic')
tmp = root / 'tmp'
tmp.mkdir()
with patch('hic_to_cool._readable', side_effect=['synthetic first read-back failure', None]) as check:
    retry = convert(str(hic), BIN, root / 'converted.cool', str(tmp))
assert check.call_count == 2 and 'synthetic first read-back failure' in retry
assert cooler.Cooler(str(root / 'converted.cool')).info['sum'] == raw.info['sum']
assert len(list(tmp.glob('hictk-*/attempt-*.log'))) == 2
bad = root / 'broken.hic'
shutil.copyfile(hic, bad)
with bad.open('r+b') as handle:
    handle.truncate(3)
try:
    convert(str(bad), BIN, root / 'broken.cool', str(tmp))
except ValueError as error:
    assert 'attempt 1: exit' in str(error) and 'attempt 2: exit' in str(error)
    assert len([path for path in tmp.glob('hictk-*/attempt-*.log') if '[critical]' in path.read_text()]) >= 2
else:
    raise AssertionError('hictk converted a truncated .hic')

# genome-wide ICE that fails, then per chromosome
scopes = []


def force_first_failure(clr, nproc, **kwargs):
    scopes.append(kwargs['cis_only'])
    return balance_with(clr, nproc, **(kwargs if kwargs['cis_only'] else {**kwargs, 'max_iters': 1}))


with patch('_hic.balance_with', force_first_failure):
    result = job(root / 'convert', 'hic_to_cool.py', {'hic': hic}, {'resolution': BIN, 'normalization': 'ICE'})
assert scopes == [False, True]
assert result['facts']['weight']['cis_only'] is True and result['facts']['weight']['converged'] == [True, True]
print('ok')

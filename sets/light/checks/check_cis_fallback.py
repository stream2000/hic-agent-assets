"""A genome-wide ICE failure triggers a per-chromosome retry in conversion."""
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from _fixture import BIN, job, toy
from hic_to_cool import HICTK
from _hic import balance_with

root = Path(sys.argv[1])
raw = toy(root / 'source.cool', ('chr1', 'chr2'))
hic = root / 'source.hic'
subprocess.run([HICTK, 'convert', '-r', str(BIN), raw.uri, str(hic)], check=True, capture_output=True)
scopes = []


def force_first_failure(clr, nproc, **kwargs):
    scopes.append(kwargs['cis_only'])
    settings = kwargs if kwargs['cis_only'] else {**kwargs, 'max_iters': 1}
    return balance_with(clr, nproc, **settings)


with patch('_hic.balance_with', force_first_failure):
    result = job(root / 'convert', 'hic_to_cool.py', {'hic': hic}, {'resolution': BIN, 'normalization': 'ICE'})
assert scopes == [False, True]
assert result['facts']['weight']['cis_only'] is True
assert result['facts']['weight']['converged'] == [True, True]
assert any('per-chromosome cis ICE' in note for note in result['notes'])

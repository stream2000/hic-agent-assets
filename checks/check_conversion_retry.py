"""Recover from a failed read-back with valid hictk flags and preserve each failure diagnostic."""
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import cooler

from _fixture import BIN, toy
from hic_to_cool import HICTK, convert

root = Path(sys.argv[1])
raw = toy(root / 'source.cool')
hic = root / 'source.hic'
subprocess.run([HICTK, 'convert', '-r', str(BIN), raw.uri, str(hic)], check=True, capture_output=True)
tmp = root / 'tmp'
tmp.mkdir()
out = root / 'converted.cool'

with patch('hic_to_cool._readable', side_effect=['synthetic first read-back failure', None]) as check:
    retry = convert(str(hic), BIN, out, str(tmp))
assert check.call_count == 2 and 'synthetic first read-back failure' in retry
assert cooler.Cooler(str(out)).info['sum'] == raw.info['sum']
assert len(list(tmp.glob('hictk-*/attempt-*.log'))) == 2

# Run a real failing converter twice and check the preserved stderr from both attempts.
bad = root / 'broken.hic'
shutil.copyfile(hic, bad)
with bad.open('r+b') as handle:
    handle.truncate(3)
try:
    convert(str(bad), BIN, root / 'broken.cool', str(tmp))
except ValueError as error:
    message = str(error)
    assert 'attempt 1: exit' in message and 'attempt 2: exit' in message
    assert len([path for path in tmp.glob('hictk-*/attempt-*.log') if '[critical]' in path.read_text()]) >= 2
else:
    raise AssertionError('hictk unexpectedly converted a truncated .hic')

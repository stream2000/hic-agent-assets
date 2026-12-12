"""compartment_profiles (profile_plot.py): one chromosome (the first with values, or a named one in any spelling) and
chrom genome (every chromosome with values in the first track, in its order, side by side); profiles.tsv holds chrom and
start; start/end with genome are refused."""
import sys
from pathlib import Path

import pandas as pd

from _fixture import job, parameters

root = Path(sys.argv[1])
tracks = []
for label, group, sign in (('A1', 'A', 1), ('B1', 'B', -1)):
    rows = [dict(chrom=c, start=s, end=s + 100, E1=sign * (1 if s % 200 else -1) if c != 'chrM' else None)
            for c in ('chr1', 'chr2', 'chrM') for s in range(0, 400, 100)]
    path = root / f'{label}.tsv'
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False)
    tracks.append({'label': label, 'path': str(path), 'group': group})

result = job(root / 'genome', 'profile_plot.py', {'tracks': tracks}, parameters('compartment_profiles', chrom='genome'))
table = pd.read_csv(root / 'genome' / 'out' / 'profiles.tsv', sep='\t')
assert list(table.columns) == ['chrom', 'start', 'A1', 'B1'], table.columns
assert list(dict.fromkeys(table.chrom)) == ['chr1', 'chr2'] and len(table) == 8, table      # chrM has no E1
assert result['facts']['chrom'] == 'genome' and result['facts']['chroms'] == ['chr1', 'chr2'], result['facts']
assert not result['files']  # the profiles figure is drawn separately from this table
assert table.A1.tolist() == [-1, 1, -1, 1] * 2 and table.B1.tolist() == [1, -1, 1, -1] * 2

result = job(root / 'one', 'profile_plot.py', {'tracks': tracks}, parameters('compartment_profiles', chrom='2', start=100))
table = pd.read_csv(root / 'one' / 'out' / 'profiles.tsv', sep='\t')
assert set(table.chrom) == {'chr2'} and list(table.start) == [100, 200, 300], table      # the track's own spelling
assert result['facts']['chrom'] == '2'
result = job(root / 'first', 'profile_plot.py', {'tracks': tracks}, parameters('compartment_profiles'))
assert result['facts']['chroms'] == ['chr1']

try:
    job(root / 'bad', 'profile_plot.py', {'tracks': tracks}, parameters('compartment_profiles', chrom='genome', end=200))
    raise AssertionError('start/end with chrom genome')
except ValueError as error:
    assert 'every chromosome whole' in str(error)
print('compartment_profiles: one chromosome and the genome')

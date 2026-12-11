"""Every column of a recipe's archived outputs has a meaning where the agent reads it (`hic describe --detail`): its
table's own text in `outputs:`, the text the name has in another table of the measure, or the shared one
(columns.yaml), as describe resolves it (hicrun.catalog.column_meaning).
The outputs are those of the measure rows of tests/cases.yaml (tests/expected/<id>/), each file read as the table whose
`file` it is. The columns no definition describes yet are listed in column_gaps.tsv (measure, file, column): a column
missing from both fails, and so does a listed column that now has a meaning (take it off the list).

    python tests/definitions/check_column_meanings.py <tmp>            # the check
    python tests/definitions/check_column_meanings.py --write-gaps     # write column_gaps.tsv as it stands"""
import os
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
os.environ['HICRUN_ASSETS'] = str(root)
from hicrun import catalog  # noqa: E402

GAPS = Path(__file__).with_name('column_gaps.tsv')
records = catalog.measures()
found = set()
for row in yaml.safe_load((root / 'tests' / 'cases.yaml').read_text()):
    record = records.get(row.get('measure'))
    if not record:
        continue
    tables = {spec.get('file'): spec for spec in (record.get('outputs') or {}).values() if isinstance(spec, dict)}
    folder = root / 'tests' / 'expected' / row['id']
    for path in sorted(folder.glob('*.tsv')):
        with open(path) as handle:
            header = handle.readline().rstrip('\n').split('\t')
        own = (tables.get(path.name) or {}).get('columns') or {}
        for column in header:
            if column and catalog.column_meaning(column, own, record) is None:
                found.add((row['measure'], path.name, column))
if sys.argv[1:] == ['--write-gaps']:
    GAPS.write_text('measure\tfile\tcolumn\n' + ''.join('\t'.join(g) + '\n' for g in sorted(found)))
    sys.exit(print(f'{len(found)} gaps written to {GAPS}'))
listed = {tuple(line.split('\t')) for line in GAPS.read_text().splitlines()[1:] if line}
new, filled = sorted(found - listed), sorted(listed - found)
if new or filled:
    raise SystemExit(('Columns with no meaning (describe them in the table\'s `columns:` or in columns.yaml):\n'
                      + '\n'.join('  ' + ' '.join(g) for g in new) + '\n' if new else '')
                     + ('Listed in column_gaps.tsv but described now (take them off the list):\n'
                        + '\n'.join('  ' + ' '.join(g) for g in filled) if filled else ''))
print(f'ok ({len(listed)} columns still listed in {GAPS.name})')

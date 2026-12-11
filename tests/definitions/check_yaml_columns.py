"""Every outputs.*.columns description in the measure and query YAMLs loads as text (an unquoted comma in a flow
mapping makes YAML read the rest as a new column with no description, and the description page prints None), unless
the column has a shared meaning (columns.yaml), which a column listed with no text takes; and every output table name
loads as a string (an unquoted `null:` or `yes:` key loads as None or True and breaks `hic describe`)."""
import glob
import os
from pathlib import Path

import yaml

os.environ['HICRUN_ASSETS'] = str(Path(__file__).resolve().parents[2])
from hicrun import catalog  # noqa: E402

root = Path(__file__).resolve().parents[2]
bad = []
for f in sorted(glob.glob(str(root / 'measures' / '*.yaml')) + glob.glob(str(root / 'queries' / '*.yaml'))):
    d = yaml.safe_load(open(f)) or {}
    for table, o in (d.get('outputs') or {}).items():
        if not isinstance(table, str):
            bad.append(f'{Path(f).name} output name {table!r} (quote it)')
        if isinstance(o, dict) and isinstance(o.get('columns'), dict):
            bad += [f'{Path(f).name} {table}: {k!r}' for k, v in o['columns'].items()
                    if v is None and catalog.column_meaning(str(k).split('/')[0]) is None]
if bad:
    raise SystemExit('YAML keys or descriptions that do not load as text:\n' + '\n'.join(bad))
print('ok')

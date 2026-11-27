"""Every outputs.*.columns description in the measure and query YAMLs loads as text (an unquoted comma in a flow
mapping makes YAML read the rest as a new column with no description, and the description page prints None),
and every output table name loads as a string (an unquoted `null:` or `yes:` key loads as None or True and breaks
`hic describe`)."""
import glob
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
bad = []
for f in sorted(glob.glob(str(root / 'measures' / '*.yaml')) + glob.glob(str(root / 'queries' / '*.yaml'))):
    d = yaml.safe_load(open(f)) or {}
    for table, o in (d.get('outputs') or {}).items():
        if not isinstance(table, str):
            bad.append(f'{Path(f).name} output name {table!r} (quote it)')
        if isinstance(o, dict) and isinstance(o.get('columns'), dict):
            bad += [f'{Path(f).name} {table}: {k!r}' for k, v in o['columns'].items() if v is None]
if bad:
    raise SystemExit('YAML keys or descriptions that do not load as text:\n' + '\n'.join(bad))
print('ok')

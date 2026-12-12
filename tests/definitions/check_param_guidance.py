"""Every parameter the caller can set is explained where the caller reads it (`hic describe`):
- every parameter has a level (a parameter with none never shows under "Set for your question");
- every value a measure or query accepts other than its default (`choices`, `alternatives` keys) has a text, its own
  or the shared definition's (parameters.yaml), as describe resolves it (hicrun.describe.param_entry);
- a parameter entry has only the known fields (an unquoted comma in a flow mapping makes YAML read the rest of a
  source as a new field, and the source is cut short);
- every name in parameters.yaml is a parameter of some measure or query, with known guidance or display fields."""
import glob
import os
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
os.environ['HICRUN_ASSETS'] = str(root)
from hicrun import catalog  # noqa: E402
from hicrun.describe import param_entry  # noqa: E402

FIELDS = {'default', 'type', 'level', 'source', 'says', 'choices', 'alternatives', 'nearest', 'finest', 'layers', 'prefer',
          'render_only', 'decision', 'auto', 'check'}   # decision, auto, check: shapes checked by check_decision_fields.py
LEVELS = {'locked', 'convention', 'question'}
shared = catalog.shared_parameters()
bad, used = [], set()
for f in sorted(glob.glob(str(root / 'measures' / '*.yaml')) + glob.glob(str(root / 'queries' / '*.yaml'))):
    record = yaml.safe_load(open(f)) or {}
    where = f'{Path(f).parent.name}/{Path(f).name}'
    for key, entry in (record.get('parameters') or {}).items():
        used.add(key)
        if not isinstance(entry, dict):
            bad.append(f'{where} {key}: not a mapping (default, level, source)')
            continue
        extra = sorted(str(x) for x in set(entry) - FIELDS)
        if extra:
            bad.append(f'{where} {key}: unknown field(s) {extra} (quote a source that holds a comma)')
        if entry.get('level') not in LEVELS:
            bad.append(f'{where} {key}: level {entry.get("level")!r} (locked, convention or question)')
        if entry.get('level') == 'locked':
            continue
        for value, text in param_entry(key, entry)['alternatives']:
            if not text:
                bad.append(f'{where} {key}={value!r}: no text saying when to use it (write it in alternatives, or in '
                           f'parameters.yaml when {key} means the same everywhere)')
for key, entry in shared.items():
    if key not in used:
        bad.append(f'parameters.yaml {key}: no measure or query has this parameter')
    if 'display_only' in entry and not isinstance(entry['display_only'], bool):
        bad.append(f'parameters.yaml {key}: display_only must be a boolean')
    if 'unit' in entry and entry['unit'] != 'bp':
        bad.append(f'parameters.yaml {key}: unknown display unit')
    extra = sorted(set(entry or {}) - {'says', 'source', 'alternatives', 'unit', 'display_only'})
    if extra:
        bad.append(f'parameters.yaml {key}: unknown field(s) {extra}')
if bad:
    sys.exit('parameters a caller cannot read the meaning of:\n' + '\n'.join(bad))
print('ok')

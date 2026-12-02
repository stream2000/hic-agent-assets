"""A problem's action (the `->` line of a call result) points only at what the reader can pass:

- every `<name>=` in a measure's problem action is a parameter or an input of that measure;
- a measure a verified query runs as a step forwards its problems into the query's result ("From step ..."), where the
  query's own parameters are what the agent passes: there a `<name>=` the query does not take names the measure call
  it belongs to ('a compartment_eigenvector call with orientation=gene_density'), so it is not read as a query parameter.
Reads YAML and the query code only."""
import glob
import re
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
queries = {}
for f in sorted(glob.glob(str(root / 'queries' / '*.yaml'))):
    q = yaml.safe_load(open(f))
    queries[q['name']] = (set(q.get('parameters') or {}), (root / 'queries' / q['code']).read_text())
bad, seen = [], 0
for f in sorted(glob.glob(str(root / 'measures' / '*.yaml'))):
    m = yaml.safe_load(open(f))
    name, own = m['name'], set(m.get('parameters') or {}) | set(m.get('inputs') or {})
    for pr in m.get('problems') or []:
        action = pr.get('action') or ''
        for token in re.findall(r'\b([a-z_][a-z0-9_]*)=', action):
            seen += 1
            if token not in own:
                bad.append(f'{name}: action names {token}=, not a parameter or input of {name}')
            for q, (qparams, code) in queries.items():
                if re.search(rf"['\"]{name}['\"]", code) and token not in qparams and name not in action:
                    bad.append(f'{name}: action names {token}= without {name}; {q} runs it as a step and takes no '
                               f'{token}=')
if bad:
    print('\n'.join(bad))
    sys.exit(1)
print(f'ok: {seen} parameter pointers in problem actions, each a parameter of its measure and named with it where a '
      'query forwards it')

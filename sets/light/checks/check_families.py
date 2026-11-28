"""Every asset placed in an analysis family (families.yaml, AUTHORING.md § Families) is placed completely and fits the
screen an agent reads it on. Assets with none of the family fields are not placed yet and are not checked.

- a placed query or measure has `family`, `aspect` (a query: a list), `question` and `not_for`; `also_in`, when given,
  is one `<family>/<aspect>`; every family and aspect named exists in families.yaml;
- `question` and `not_for` are one sentence of at most LINE characters each: find prints them uncut on every hit, and
  with 8 rows and a family table the page has to stay inside what the agent's client shows of one call (Codex keeps
  10,000 tokens per call by default, head and tail; agents set 2,500-5,000 on many discovery calls);
- find's whole page for each sub-question text of a family is at most PAGE characters (12,000, about 3,000 tokens: of
  the 63 discovery calls of the light Sol runs that set max_output_tokens, 58 set 3,000 or more);
- every family has a title, a guide, a source and its aspects, and every aspect has at least one asset.
"""
import os
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
os.environ['HICRUN_ASSETS'] = str(root)
from hicrun import catalog  # noqa: E402

LINE = 220            # characters per question / not_for line
PAGE = 12000          # a whole find page with one or two family tables: about 3,000 tokens
FIELDS = ('family', 'aspect', 'question', 'not_for')

fams = catalog.families()
bad = []
for name, f in fams.items():
    for key in ('title', 'guide', 'source', 'aspects'):
        if not f.get(key):
            bad.append(f'families.yaml {name}: no {key}')
used = {(f, a) for f, x in fams.items() for a in (x.get('aspects') or {})}
filled = set()
for kind, records in (('queries', catalog.queries()), ('measures', catalog.measures())):
    for n, r in records.items():
        if not any(k in r for k in FIELDS + ('also_in',)):
            continue
        where = f'{kind}/{n}.yaml'
        for k in FIELDS:
            if not r.get(k):
                bad.append(f'{where}: placed in a family but has no {k}')
        aspects = r.get('aspect') if isinstance(r.get('aspect'), list) else [r.get('aspect')]
        if kind == 'measures' and isinstance(r.get('aspect'), list):
            bad.append(f'{where}: a measure answers one aspect (a query may list several)')
        if r.get('family') not in fams:
            bad.append(f'{where}: family {r.get("family")!r} is not in families.yaml')
        for a in aspects:
            if (r.get('family'), a) not in used:
                bad.append(f'{where}: aspect {a!r} is not an aspect of {r.get("family")}')
            filled.add((r.get('family'), a))
        if r.get('also_in'):
            fam, _, a = str(r['also_in']).partition('/')
            if (fam, a) not in used:
                bad.append(f'{where}: also_in {r["also_in"]!r} names no family/aspect of families.yaml')
            filled.add((fam, a))
        for k in ('question', 'not_for'):
            text = ' '.join(str(r.get(k) or '').split())
            if len(text) > LINE:
                bad.append(f'{where}: {k} has {len(text)} characters (at most {LINE}: it is printed uncut on every hit)')
for f, a in sorted(used - filled):
    bad.append(f'families.yaml {f}: aspect {a} has no asset (remove it or place the asset that answers it)')
for name, f in fams.items():
    for a, text in (f.get('aspects') or {}).items():
        page = catalog.find_text(text)
        if len(page) > PAGE:
            bad.append(f'find "{text}": {len(page)} characters (at most {PAGE})')
if bad:
    sys.exit('family placements an agent cannot read whole:\n' + '\n'.join(bad))
print('ok')

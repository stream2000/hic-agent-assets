"""Every query and measure can be found and told apart by its brief entry (`hic describe`):

- it names one or two analysis keywords (`keywords: [main, second]`), each a key of keywords.yaml, and has a
  `question` and a `not_for` (its `hic describe` entry); every keyword of the table has an asset;
- a query's `steps:` name, by measure name, every measure its code calls (the Steps line of its brief entry is read
  from them).
"""
import os
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ['HICRUN_ASSETS'] = str(root)
from hicrun import catalog  # noqa: E402

CALL = re.compile(r"""hic\.measure\(\s*['"](\w+)['"]""")

table = catalog.keywords()
bad = [] if table else ['keywords.yaml: no keywords']
used = set()
for kind, records in (('queries', catalog.queries()), ('measures', catalog.measures())):
    for n, r in records.items():
        where = f'{kind}/{n}.yaml'
        kws = r.get('keywords')
        if not isinstance(kws, list) or not 1 <= len(kws) <= 2 or len(set(kws)) != len(kws):
            bad.append(f'{where}: keywords is {kws!r} (one or two distinct keys of keywords.yaml)')
            kws = kws if isinstance(kws, list) else []
        for k in kws:
            if k not in table:
                bad.append(f'{where}: keyword {k!r} is not in keywords.yaml ({", ".join(table)})')
            used.add(k)
        for k in ('family', 'aspect', 'also_in', 'user_says', 'readings_by_aspect'):
            if k in r:
                bad.append(f'{where}: {k} is retired (keywords, readings_by_section)')
        for k in ('question', 'not_for'):
            if not r.get(k):
                bad.append(f'{where}: no {k} (its brief entry)')
        if kind == 'queries':
            named = set(catalog.query_steps(r))
            code = catalog.query_code(r).read_text()
            for m in sorted(set(CALL.findall(code)) - named):
                bad.append(f'{where}: the code calls {m}, which steps: does not name')
for n, r in catalog.methods().items():
    if 'user_says' in r:
        bad.append(f'methods/{n}.yaml: user_says is retired')
for k in sorted(set(table) - used):
    bad.append(f'keywords.yaml: {k} has no asset')
if bad:
    sys.exit('assets that hic list or hic describe cannot place:\n' + '\n'.join(bad))
print('ok')

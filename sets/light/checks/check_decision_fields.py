"""The decision fields of the measure and query YAMLs point at things that exist (DESIGN of the decision pilot, 11-28):
- readings: main and beside name a column of a declared output table (a measure) or of a measure step's table (a
  query: step = a result name of the query, or values = its per-sample table); a `where` names a column of that table;
  every reading says what it answers;
- auto (a parameter's data rule): rule, source, needs, fallback; needs are data inputs or references of the measure
  (the rule reads the data and the registry, never a comparison or a condition); the fallback is a value the parameter
  accepts; `auto` is one of the parameter's choices;
- decision: one sentence of text;
- problems (validity conditions): kind, when, object, means, action; `when` reads summary columns; every name=value in
  the action is a parameter of the measure with a value it accepts, or an input; a bare word in backticks is a column,
  a parameter or a measure."""
import glob
import re
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
bad = []
measures = {Path(f).stem: yaml.safe_load(open(f)) or {} for f in glob.glob(str(root / 'measures' / '*.yaml'))}
queries = {Path(f).stem: yaml.safe_load(open(f)) or {} for f in glob.glob(str(root / 'queries' / '*.yaml'))}
# the result names a query binds to measures, as written in its code: results['<name>'] = hic.measure('<measure>' ...
STEP = re.compile(r"""(?:results\[['"](\w+)['"]\]|(\w+))\s*=\s*(?:_check\(hic,\s*['"][^'"]*['"],\s*)?(?:timed\(['"][^'"]*['"],\s*lambda:\s*)?hic\.measure\(\s*['"](\w+)['"]""")


def columns(record, table):
    """Column names of a measure output table (a 'a/b/c' or 'a..b' key names several)."""
    out = (record.get('outputs') or {}).get(table)
    if not isinstance(out, dict):
        return None
    names = set()
    for key in (out.get('columns') or {}):
        for part in str(key).split('/'):
            names.add(part.strip())
    if table == (record.get('summary') or {}).get('table'):
        names |= set((record.get('summary') or {}).get('columns') or [])
    return names


def accepted(entry):
    vals = {str(v) for v in (entry.get('choices') or [])} | {str(k) for k in (entry.get('alternatives') or {})}
    return vals | {str(entry.get('default'))}


def check_reading(where, r, cols_of):
    if not isinstance(r, dict):
        bad.append(f'{where}: not a mapping')
        return
    if not r.get('answers'):
        bad.append(f'{where}: no answers text')
    cols = cols_of(r)
    if cols is None:
        bad.append(f'{where}: table {r.get("table")!r} (step {r.get("step")!r}) is not a declared output')
        return
    for c in [r.get('column')] + list(r.get('also') or []):
        # the equal-depth branch writes <column>_equal_depth beside each summary column of a depth-sensitive step
        if c not in cols and not (str(c).endswith('_equal_depth') and str(c)[:-len('_equal_depth')] in cols):
            bad.append(f'{where}: column {c!r} is not in that table')
    for c in (r.get('where') or {}):
        if c not in cols:
            bad.append(f'{where}: where column {c!r} is not in that table')


def check_readings(name, record, cols_of, scope=''):
    block = record if scope else record.get('readings')
    if block is None:
        return
    if not isinstance(block, dict) or 'main' not in block or set(block) - {'main', 'beside', 'change'}:
        bad.append(f'{name} readings{scope}: needs main (and optional beside, change)')
        return
    check_reading(f'{name} readings{scope}.main', block['main'], cols_of)
    for i, r in enumerate(block.get('beside') or []):
        check_reading(f'{name} readings{scope}.beside[{i}]', r, cols_of)


for name, m in sorted(measures.items()):
    if 'robust' in m and 'readings' in m:
        bad.append(f'{name}: both robust and readings (readings replaces robust)')
    summary_table = (m.get('summary') or {}).get('table')
    check_readings(name, m, lambda r, m=m: columns(m, r.get('table') or summary_table))
    params = m.get('parameters') or {}
    inputs = set(m.get('inputs') or {})
    refs = set(m.get('references') or [])
    for key, entry in params.items():
        if not isinstance(entry, dict):
            continue
        if 'decision' in entry and not (isinstance(entry['decision'], str) and entry['decision'].strip()):
            bad.append(f'{name} {key}: decision is not text')
        auto = entry.get('auto')
        if auto is None:
            continue
        missing = [f for f in ('rule', 'source', 'needs', 'fallback') if not auto.get(f)]
        if missing:
            bad.append(f'{name} {key}: auto lacks {missing}')
        for need in auto.get('needs') or []:
            if need not in inputs | refs | {'registry'}:
                bad.append(f'{name} {key}: auto needs {need!r}, which is not a data input or reference of the measure '
                           f'(inputs {sorted(inputs)}, references {sorted(refs)})')
        if 'auto' not in [str(c) for c in entry.get('choices') or []] or str(entry.get('default')) != 'auto':
            bad.append(f'{name} {key}: auto rule but default/choices do not hold auto')
        if str(auto.get('fallback')) not in accepted(entry):
            bad.append(f'{name} {key}: auto fallback {auto.get("fallback")!r} is not a value it accepts')
    summary_cols = set((m.get('summary') or {}).get('columns') or [])
    for i, pr in enumerate(m.get('problems') or []):
        where = f'{name} problems[{i}]'
        missing = [f for f in ('kind', 'when', 'object', 'means', 'action') if not pr.get(f)]
        if missing:
            bad.append(f'{where}: lacks {missing}')
            continue
        for word in re.findall(r'[A-Za-z_][A-Za-z0-9_]*', pr['when']):
            if word not in summary_cols and word not in ('and', 'or', 'not'):
                bad.append(f'{where}: when reads {word!r}, not a summary column')
        for col in pr.get('facts') or []:
            if col not in summary_cols:
                bad.append(f'{where}: facts names {col!r}, not a summary column')
        for k, v in re.findall(r'(\w+)=([\w.+-]*)', pr['action']):
            if k in params:
                if v and v not in accepted(params[k]) and not v.startswith('<'):
                    bad.append(f'{where}: action {k}={v}: not a value {k} accepts')
            elif k not in inputs:
                bad.append(f'{where}: action {k}=: not a parameter or input of {name}')
        for word in re.findall(r'`(\w+)`', pr['action']):
            cols = set().union(*[columns(m, t) or set() for t in (m.get('outputs') or {})])
            if word not in cols | set(params) | set(measures):
                bad.append(f'{where}: action names `{word}`, not a column, parameter or measure')

for name, q in sorted(queries.items()):
    if 'robust' in q and 'readings_by_aspect' in q:
        bad.append(f'{name}: both robust and readings_by_aspect')
    if 'readings' in q:
        bad.append(f'{name}: a query declares readings_by_aspect (per sub-question); readings is the measure form')
    block = q.get('readings_by_aspect')
    if block is None:
        continue
    code = (root / 'queries' / q.get('code', f'{name}.py')).read_text()
    steps = {a or b: meas for a, b, meas in STEP.findall(code)}
    # results bound from a helper's e1_concordance call (compartment_comparison's axis readings)
    steps.update({k: 'e1_concordance' for k in re.findall(r"results\['(\w+)'\]\s*=\s*gene_axis(?:\['pc'\])?\['result'\]", code)})
    steps.update({k: 'compartment_strength' for k in re.findall(r"results\['(\w+)'\]\s*=\s*gene_axis\['strength'\]", code)})
    per_sample = set()
    for m in set(steps.values()):
        per_sample |= set((measures.get(m, {}).get('summary') or {}).get('columns') or [])
    head = code.find("cols = ['sample'")     # the query's per-sample values table
    per_sample |= set(re.findall(r"'(\w+)'", code[head:code.find(']', head)])) if head >= 0 else set()

    def cols_of(r, steps=steps, per_sample=per_sample):
        if r.get('step') == 'values':
            return per_sample
        meas = steps.get(r.get('step'))
        return None if meas is None else columns(measures[meas], r.get('table') or (measures[meas].get('summary') or {}).get('table'))

    aspects = q.get('aspect') or []
    for aspect, sub in block.items():
        if aspect not in aspects:
            bad.append(f'{name} readings.{aspect}: not an aspect of the query {aspects}')
        check_readings(name, sub, cols_of, scope=f'.{aspect}')

if bad:
    sys.exit('decision fields that point at nothing:\n' + '\n'.join(bad))
print('ok')

"""The decision fields of the measure and query YAMLs point at things that exist:
- readings: main, also and beside name a column of a declared output table (a measure) or of a measure step's table (a
  query: step = a result name of the query, or values = its per-sample table); a `where` names a column of that table;
  every reading says what it answers; sense, least_difference, test and ranks name values and columns that exist;
  defined_where names columns of the table; across (one table along the values of a choice) names its table, column
  and by column, and one of param (a parameter of the measure) or at;
- auto (a parameter's data rule): rule, source, needs, fallback; needs are data inputs or references of the measure
  (the rule reads the data and the registry, never a comparison or a condition); the fallback is a value the parameter
  accepts; `auto` is one of the parameter's choices;
- decision: one sentence of text;
- problems (validity conditions): kind, when, object, means, action; `when` reads summary columns; every name=value in
  the action is a parameter of the measure with a value it accepts, or an input; a bare word in backticks is a column,
  a parameter or a measure; where a query runs the measure as a step (its problems are forwarded into the query's
  result), a name= the query does not take names the measure call it belongs to."""
import glob
import re
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
bad = []
measures = {Path(f).stem: yaml.safe_load(open(f)) or {} for f in glob.glob(str(root / 'measures' / '*.yaml'))}
queries = {Path(f).stem: yaml.safe_load(open(f)) or {} for f in glob.glob(str(root / 'queries' / '*.yaml'))}
forwarding = {q['name']: (set(q.get('parameters') or {}), (root / 'queries' / q['code']).read_text())
              for q in queries.values()}
# the result names a query binds to measures, as written in its code: results['<name>'] = hic.measure('<measure>' ...
# (any dict: out['<name>'] = ...), or <name> = hic.measure(...), optionally inside _check(hic, '<step>', ...)
STEP = re.compile(r"""(?:\w+\[['"](\w+)['"]\]|(\w+))\s*=\s*(?:_check\(hic,\s*f?['"][^'"]*['"],\s*)?(?:timed\(['"][^'"]*['"],\s*lambda:\s*)?hic\.measure\(\s*['"](\w+)['"]""")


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


def check_reading(where, r, cols_of, params=None):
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
    # the fields that set readings against each other (AUTHORING: Readings set against each other)
    if r.get('sense') not in (None, 'same', 'opposite'):
        bad.append(f'{where}: sense is same or opposite, not {r.get("sense")!r}')
    if r.get('sense') == 'opposite' and not r.get('differs_by'):
        bad.append(f'{where}: sense: opposite needs differs_by (it says how a fork reads against its base)')
    least = r.get('least_difference')
    if least is not None and not isinstance(least, (int, float)) and least not in cols:
        bad.append(f'{where}: least_difference {least!r} is neither a number nor a column of that table')
    test = r.get('test')
    if test is not None:
        named = []
        # blocks (the item table and its chromosome column, checked by the core's catalog) goes beside binomial or
        # rows, or alone with a value per block of a ranks reading
        kinds = [k for k in ('binomial', 'p', 'rows') if isinstance(test, dict) and k in test]
        if not isinstance(test, dict) or set(test) - {'binomial', 'p', 'rows', 'blocks'} or len(kinds) > 1 \
                or not (kinds or 'blocks' in test):
            bad.append(f'{where}: test is one of {{binomial: [a, b]}}, {{p: column}}, {{rows: {{count, total}}}}, '
                       'each with blocks: beside it, or blocks: alone')
        elif not kinds:
            named = []
        elif 'binomial' in test:
            named = list(test['binomial']) if isinstance(test['binomial'], list) and len(test['binomial']) == 2 else [None]
        elif 'p' in test:
            named = [test['p']]
        else:
            rows = test['rows'] if isinstance(test['rows'], dict) else {}
            named = [rows.get('count')] + ([rows['total']] if rows.get('total') else [])
            if not r.get('ranks'):
                bad.append(f'{where}: test: {{rows: ...}} sets rows against each other and needs ranks')
        for c in named:
            if c not in cols:
                bad.append(f'{where}: test column {c!r} is not in that table')
    # against names the parameter whose value is the row every other row is set against (a negative control)
    if r.get('against') is not None:
        if not r.get('ranks'):
            bad.append(f'{where}: against needs ranks (it sets rows against the one the parameter names)')
        if params is not None and r['against'] not in params:
            bad.append(f'{where}: against {r["against"]!r} is not a parameter of the measure')
    if r.get('why_empty') is not None and r['why_empty'] not in cols:
        bad.append(f'{where}: why_empty column {r["why_empty"]!r} is not in that table')
    # the rows a reading is defined on (an empty cell elsewhere is empty by definition)
    for c in (r.get('defined_where') or {}):
        if c not in cols:
            bad.append(f'{where}: defined_where column {c!r} is not in that table')
    # hicrun writes each sample's name, condition and unit (and registry fields) beside a per-sample summary row
    added = {'sample', 'condition', 'unit', 'replicate', 'cohort', 'batch', 'series'}
    # ranks: false (an across whose values are other scales, not choices) names no column
    if r.get('ranks') not in (None, False) and r['ranks'] not in cols and not (r['ranks'] in added and r.get('step') is None):
        bad.append(f'{where}: ranks column {r["ranks"]!r} is not in that table')


def names(of, reading):
    # as hicrun.result.names_reading: a column names the reading with no where:, {column:, where:} the one with it
    if isinstance(of, dict):
        return reading.get('column') == of.get('column') and (reading.get('where') or {}) == (of.get('where') or {})
    return reading.get('column') == of and not reading.get('where')


def check_readings(name, record, cols_of, scope='', params=None):
    block = record if scope else record.get('readings')
    if block is None:
        return
    if not isinstance(block, dict) or 'main' not in block or set(block) - {'main', 'also', 'beside', 'across', 'change'}:
        bad.append(f'{name} readings{scope}: needs main (and optional also, beside, across, change)')
        return
    check_reading(f'{name} readings{scope}.main', block['main'], cols_of, params)
    # also holds the main reading of another comparison the call makes (each stratum, the pairs of maps); beside
    # holds forks of a reading only, and an also reading is no fork
    # (a query section's also: is this list of readings too; a reading's own also: [column] names paired columns)
    for i, r in enumerate(block.get('also') or []):
        check_reading(f'{name} readings{scope}.also[{i}]', r, cols_of, params)
        if isinstance(r, dict) and (r.get('differs_by') or r.get('of')):
            bad.append(f'{name} readings{scope}.also[{i}]: an also reading answers another comparison, '
                       'it is no fork (no differs_by: or of:)')
    for i, r in enumerate(block.get('beside') or []):
        check_reading(f'{name} readings{scope}.beside[{i}]', r, cols_of, params)
    # across: one table along the values of a choice, set against the rows at the main value
    readings = [x for x in [block['main'], *(block.get('also') or []), *(block.get('beside') or [])] if isinstance(x, dict)]
    for i, r in enumerate(block.get('beside') or []):
        if isinstance(r, dict) and 'of' in r and not any(names(r['of'], x) for x in readings if x is not r):
            bad.append(f'{name} readings{scope}.beside[{i}]: of {r["of"]!r} names no other reading (a column with no '
                       'where, or {column:, where:})')
    for i, a in enumerate(block.get('across') or []):
        where = f'{name} readings{scope}.across[{i}]'
        if not isinstance(a, dict) or not a.get('table'):
            bad.append(f'{where}: a mapping with table:, column:, by:, param: or at:, answers:')
            continue
        check_reading(where, {k: v for k, v in a.items() if k in ('table', 'column', 'answers', 'where', 'why_empty',
                                                                   'defined_where', 'ranks')}, cols_of, params)
        cols = cols_of(a) or set()
        if a.get('by') not in cols:
            bad.append(f'{where}: by column {a.get("by")!r} is not in that table (write it into its columns:)')
        if ('param' in a) == ('at' in a):
            bad.append(f'{where}: one of param: (the parameter whose value the main reading uses) or at:')
        if 'param' in a and params is not None and a['param'] not in params:
            bad.append(f'{where}: param {a["param"]!r} is not a parameter of the measure')
        if 'of' in a and not any(names(a['of'], x) for x in readings):
            bad.append(f'{where}: of {a["of"]!r} names no reading (a column with no where, or {{column:, where:}})')
        if a.get('lower_bound') is not None and a['lower_bound'] not in cols:
            bad.append(f'{where}: lower_bound column {a["lower_bound"]!r} is not in that table')


for name, m in sorted(measures.items()):
    summary_table = (m.get('summary') or {}).get('table')
    check_readings(name, m, lambda r, m=m: columns(m, r.get('table') or summary_table), params=m.get('parameters') or {})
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
        params = m.get('parameters') or {}
        for part in str(pr['when']).split(' and '):
            word = re.match(r'\s*([A-Za-z_]\w*)\s*(==|!=)\s*([A-Za-z_][\w.+-]*)\s*$', part)
            if word:        # a parameter against a value it accepts (AUTHORING: problems)
                entry = params.get(word.group(1))
                if not isinstance(entry, dict) or word.group(3) not in accepted(entry):
                    bad.append(f'{where}: when compares {word.group(1)!r} with {word.group(3)!r}, not a parameter and '
                               'a value it accepts')
                continue
            for w in re.findall(r'[A-Za-z_][A-Za-z0-9_]*', part):
                if w not in summary_cols and w != 'units_per_condition':
                    bad.append(f'{where}: when reads {w!r}, not a summary column (or units_per_condition)')
        for col in pr.get('facts') or []:
            if col not in summary_cols:
                bad.append(f'{where}: facts names {col!r}, not a summary column')
        for k, v in re.findall(r'(\w+)=([\w.+-]*)', pr['action']):
            if k in params:
                if v and v not in accepted(params[k]) and not v.startswith('<'):
                    bad.append(f'{where}: action {k}={v}: not a value {k} accepts')
            elif k not in inputs:
                bad.append(f'{where}: action {k}=: not a parameter or input of {name}')
            # a query that runs this measure as a step forwards the problem into its own result, where the agent passes
            # the query's parameters: a name= the query does not take must name the measure call it belongs to
            for q, (qparams, code) in forwarding.items():
                if k not in qparams and name not in pr['action'] and re.search(rf"['\"]{name}['\"]", code):
                    bad.append(f'{where}: action {k}= without {name}; {q} runs it as a step and takes no {k}=')
        for word in re.findall(r'`(\w+)`', pr['action']):
            cols = set().union(*[columns(m, t) or set() for t in (m.get('outputs') or {})])
            if word not in cols | set(params) | set(measures):
                bad.append(f'{where}: action names `{word}`, not a column, parameter or measure')

for name, q in sorted(queries.items()):
    if 'readings' in q:
        bad.append(f'{name}: a query declares readings_by_section (per section of its answer block); readings is the measure form')
    block = q.get('readings_by_section')
    if block is None:
        continue
    code = (root / 'queries' / q.get('code', f'{name}.py')).read_text()
    # the steps and the page sections can be written by a shared file of the queries folder the query loads by path
    # (_compartments.py): its steps count as the query's
    shared = ''.join((root / 'queries' / f).read_text() for f in dict.fromkeys(re.findall(r"['\"](_\w+\.py)['\"]", code))
                     if (root / 'queries' / f).is_file())
    steps = {a or b: meas for a, b, meas in STEP.findall(code + shared)}
    per_sample = set()
    for m in set(steps.values()):
        per_sample |= set((measures.get(m, {}).get('summary') or {}).get('columns') or [])
    head = code.find("cols = ['sample'")     # the query's per-sample values table
    per_sample |= set(re.findall(r"'(\w+)'", code[head:code.find(']', head)])) if head >= 0 else set()
    # the compared metrics of the per-sample table (METRICS = (...) in the query or the shared file), and the
    # <metric>_equal_depth column hicrun writes beside a metric redone at equal depth
    for body in re.findall(r"\w*METRICS\s*=\s*\(([^)]*)\)", code + shared):
        per_sample |= set(re.findall(r"'(\w+)'", body))
    sections = set()
    for body in re.findall(r"^SECTIONS\s*=\s*\(([^)]*)\)", code + shared, re.M):
        sections |= set(re.findall(r"'(\w+)'", body))

    def cols_of(r, steps=steps, per_sample=per_sample):
        if r.get('step') == 'values':
            return per_sample
        meas = steps.get(r.get('step'))
        return None if meas is None else columns(measures[meas], r.get('table') or (measures[meas].get('summary') or {}).get('table'))

    for section, sub in block.items():
        if f"**{section}**" not in code + shared and section not in sections:
            bad.append(f'{name} readings_by_section.{section}: no **{section}** part in the result answer block and no SECTIONS entry ({q.get("code")})')
        check_readings(name, sub, cols_of, scope=f'.{section}')

if bad:
    sys.exit('decision fields that point at nothing:\n' + '\n'.join(bad))
print('ok')

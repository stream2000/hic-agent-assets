"""The decision fields of the measure and query YAMLs point at things that exist:
- readings: main, also and beside name a column of a declared output table (a measure) or of a measure step's table (a
  query: step = a result name of the query, or values = its per-sample table); a `where` and the `basis` columns are
  columns of that table; every reading says what it answers; a query's readings use only the keys the runtime knows
  for a measure's (hicrun.result.READING_KEYS) and step; across (one table along the values of a choice) names its
  table, column and by column, and one of param (a parameter of the measure) or at; a query's section is a section
  of its page (a section name its code gives a reading: sec = '<section> ...' or section='<section> ...');
- auto (a parameter's data rule): rule, source, needs, fallback; needs are data inputs or references of the measure
  (the rule reads the data and the registry, never a comparison or a condition); the fallback is a value the parameter
  accepts; `auto` is one of the parameter's choices;
- decision: one sentence of text;
- check (the depth ratio from which a reading at full depth moves with depth: under a measure's depth_sensitive, or on
  a query's depth parameter): ratio (a number of at least 1) and source; on a parameter, rerun (the value that reads at
  equal depth, one it accepts); facts, where given, a mapping;
- problems (validity conditions): kind, when, object, means, action; `when` reads summary columns; every name=value in
  the action is a parameter of the measure with a value it accepts, or an input; a bare word in backticks is a column,
  a parameter or a measure; where a query runs the measure as a step (its problems are forwarded into the query's
  result), a name= the query does not take names the measure call it belongs to."""
import glob
import re
import sys
from pathlib import Path

import yaml
from hicrun.result import ACROSS_KEYS, READING_KEYS

root = Path(__file__).resolve().parents[2]
bad = []
measures = {Path(f).stem: yaml.safe_load(open(f)) or {} for f in glob.glob(str(root / 'measures' / '*.yaml'))}
queries = {Path(f).stem: yaml.safe_load(open(f)) or {} for f in glob.glob(str(root / 'queries' / '*.yaml'))}
forwarding = {q['name']: (set(q.get('parameters') or {}), (root / 'queries' / q['code']).read_text())
              for q in queries.values()}
# the result names a query binds to measures, as written in its code: results['<name>'] = hic.measure('<measure>' ...
# (any dict: out['<name>'] = ...), or <name> = hic.measure(...), optionally inside _check(hic, '<step>', ...)
STEP = re.compile(r"""(?:\w+\[['"](\w+)['"]\]|(\w+))\s*=\s*(?:_check\(hic,\s*f?['"][^'"]*['"],\s*)?(?:timed\(['"][^'"]*['"],\s*lambda:\s*)?hic\.measure\(\s*['"](\w+)['"]""")
PARALLEL_STEP = re.compile(r"""(?:['"](\w+)['"]\s*:|(\w+)\s*=)\s*partial\(measure,\s*['"](\w+)['"]""")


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


def check_depth_check(where, check, entry=None):
    """A `check:` block (hicrun.result.depth_check_choice reads it)."""
    if not isinstance(check, dict):
        bad.append(f'{where}: check is not a mapping (ratio, source)')
        return
    ratio = check.get('ratio')
    if not isinstance(ratio, (int, float)) or ratio < 1:
        bad.append(f'{where}: check ratio {ratio!r} is not a number of at least 1')
    if not (isinstance(check.get('source'), str) and check['source'].strip()):
        bad.append(f'{where}: check has no source')
    if 'facts' in check and not isinstance(check['facts'], dict):
        bad.append(f'{where}: check facts is not a mapping')
    if entry is not None and str(check.get('rerun')) not in accepted(entry):
        bad.append(f'{where}: check rerun {check.get("rerun")!r} is not a value the parameter accepts')


def declared(column, cols):
    """Whether a column is one of the names, or matches a name written as a pattern ('<p>_q', '*_given_span')."""
    return column in cols or any(re.fullmatch(re.sub(r'<[^>]*>|\\\*', '.+', re.escape(c)), column)
                                 for c in cols if '<' in c or '*' in c)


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
    for c in r.get('basis') or []:
        if not declared(c, cols):
            bad.append(f'{where}: basis column {c!r} is not in that table')
    if r.get('why_empty') is not None and r['why_empty'] not in cols:
        bad.append(f'{where}: why_empty column {r["why_empty"]!r} is not in that table')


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
                                                                   'basis', 'step')}, cols_of, params)
        cols = cols_of(a) or set()
        if a.get('by') not in cols:
            bad.append(f'{where}: by column {a.get("by")!r} is not in that table (write it into its columns:)')
        if ('param' in a) == ('at' in a):
            bad.append(f'{where}: one of param: (the parameter whose value the main reading uses) or at:')
        if 'param' in a and params is not None and a['param'] not in params:
            bad.append(f'{where}: param {a["param"]!r} is not a parameter of the measure')
        if 'of' in a and not any(names(a['of'], x) for x in readings):
            bad.append(f'{where}: of {a["of"]!r} names no reading (a column with no where, or {{column:, where:}})')


for name, m in sorted(measures.items()):
    summary_table = (m.get('summary') or {}).get('table')
    check_readings(name, m, lambda r, m=m: columns(m, r.get('table') or summary_table), params=m.get('parameters') or {})
    params = m.get('parameters') or {}
    if isinstance(m.get('depth_sensitive'), dict) and 'check' in m['depth_sensitive']:
        check_depth_check(f'{name} depth_sensitive', m['depth_sensitive']['check'])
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
    for key, entry in (q.get('parameters') or {}).items():
        if isinstance(entry, dict) and 'check' in entry:
            check_depth_check(f'{name} {key}', entry['check'], entry)
    if 'readings' in q:
        bad.append(f'{name}: a query declares readings_by_section (per section of its page); readings is the measure form')
    block = q.get('readings_by_section')
    if block is None:
        continue
    code = (root / 'queries' / q.get('code', f'{name}.py')).read_text()
    # the steps and the page sections can be written by a shared file of the queries folder the query loads by path
    # (_compartments.py): its steps count as the query's
    shared = ''.join((root / 'queries' / f).read_text() for f in dict.fromkeys(re.findall(r"['\"](_\w+\.py)['\"]", code))
                     if (root / 'queries' / f).is_file())
    steps = {a or b: meas for pattern in (STEP, PARALLEL_STEP) for a, b, meas in pattern.findall(code + shared)}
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

    # the section names the code gives its readings: sec = f'<section> (...' or section='<section> ...'
    given = set(re.findall(r"""(?:\bsec|\bsection)\s*=\s*f?['"]([A-Za-z_]+)\b""", code + shared)) | sections
    given |= set(re.findall(r"""def _section\([^)]*\):\s*(?:#.*\s*)*return\s+f?['"]([A-Za-z_]+)\b""", code + shared))
    for section, sub in block.items():
        if section not in given:
            bad.append(f'{name} readings_by_section.{section}: no section of the page starts with it (the code names '
                       f'{sorted(given)}; {q.get("code")})')
        for role, items in sub.items():
            for i, r in enumerate(items if isinstance(items, list) else [items]):
                extra = set(r) - (ACROSS_KEYS if role == 'across' else READING_KEYS) - {'step', 'also'} \
                    if isinstance(r, dict) else set()
                if extra:
                    bad.append(f'{name} readings_by_section.{section}.{role}: unknown keys {sorted(extra)}')
        check_readings(name, sub, cols_of, scope=f'.{section}')

if bad:
    sys.exit('decision fields that point at nothing:\n' + '\n'.join(bad))
print('ok')

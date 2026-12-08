"""Run rows of cases.yaml in this image and compare their outputs with the archived ones (tests/expected/<id>/).

    python replay.py <tests dir> <work dir> [--record] <row id> ...

The rows run one after another in one container (results.json in the work dir: per row passed, message, seconds,
log). A row's data files are copied into its work dir first (a recipe may write beside its input). --record writes the
outputs as the row's expected files instead of comparing: run it once when a row is added or a recipe's numbers change
on purpose, after the outputs were compared with the standard tool (references/). A row that does not match gives the
differences as its message.

Comparison: every expected table column must be there (new columns are allowed), with the same rows in the same order;
numbers within rtol/atol (row `tol`, default rtol 1e-6, atol 1e-9; NaN equals NaN); a text value with a space in it is
prose and only its being empty or not is compared; other text exactly. A seeded interval (seeded_intervals: the ends of
an interval read from seeded draws, the genome's blocks resampled) is one draw's result, not a behaviour: another
sampler or seed moves its ends. Its two columns are compared by what a reading takes from them: there or not, the low
end not above the high one, and whether they hold the row's point estimate, as archived; the estimate is compared as
any number. Facts: the same rules, recursively; keys with
prose by nature (notes) and run-specific ones (seconds, paths) are left out; the sentences of on_these_data are
compared as prose (how many, and that each is there). A cooler output is compared as its bin table and its pixel table.
A row with `raises` expects the recipe to stop with that exception type.

records.json is compared by structure, with no prose rule: the same gates and readings in the same order, the same row
keys, and every text (a basis such as `0.672 to 0.797`, a gate's items) the same once its numbers are taken out, the
numbers within the row's tolerance; a block interval in a basis (`block interval 0.367 to 0.412`) as a seeded interval
of the value it follows. A `.exists` file holds whether the output was there and is compared. A row
without `raises` must have expected files: a missing or empty folder fails the row.

records.json: what the measure's declaration hands over on these outputs, as the runtime reads it (hicrun.result):
its gates (`problems:` judged on the summary rows: kind, object, how many rows of how many, which) and its readings
(each main, also, beside and across reading: its rows and values, its basis or range, what each value is read against
where it has that, the reading it differs from and the rows where its sign is the other one). The page those records make is the core's to test, not this file's."""
import json
import math
import re
import runpy
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

SKIP_FACTS = {'seconds', 'notes'}
TOL = {'rtol': 1e-6, 'atol': 1e-9}
# seeded intervals named without `block`: {stem: its point estimate column} (_stats.block_interval in split_half and
# concordance)
SEEDED = {'heldout': 'heldout_strength', 'over_chance': 'same_way_over_chance'}
COMPANIONS = ('.fai', '.gzi', '.tbi', '.csi')


def load_row(tests, row_id):
    rows = [r for r in yaml.safe_load((tests / 'cases.yaml').read_text()) if r['id'] == row_id]
    if len(rows) != 1:
        raise SystemExit(f'{row_id}: {len(rows)} rows with this id in cases.yaml')
    return rows[0]


def params_of(assets, row):
    if row.get('exact_params') or not row.get('measure'):
        return row.get('params') or {}
    spec = yaml.safe_load((assets / 'measures' / f"{row['measure']}.yaml").read_text())
    return {**{k: v.get('default') for k, v in (spec.get('parameters') or {}).items()}, **(row.get('params') or {})}


def recipe_of(assets, row):
    if row.get('recipe'):
        return row['recipe']
    return yaml.safe_load((assets / 'measures' / f"{row['measure']}.yaml").read_text())['recipe']


def place(value, tests, assets, work):
    """@data/<path> -> a copy in the work dir; @set/<path> -> the asset set's file; @missing/<name> -> a path that does
    not exist; anything else as given."""
    if isinstance(value, dict):
        return {k: place(v, tests, assets, work) for k, v in value.items()}
    if isinstance(value, list):
        return [place(v, tests, assets, work) for v in value]
    if isinstance(value, str) and value.startswith('@missing/'):
        return str(work / 'missing' / value[9:])
    if isinstance(value, str) and value.startswith(('@data/', '@set/')):
        file, sep, inner = value.partition('::')
        if file.startswith('@set/'):
            return str(assets / file[5:]) + sep + inner
        source, target = tests / 'data' / file[6:], work / 'data' / file[6:]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if source.is_dir() else shutil.copy2)(source, target)
            for index in COMPANIONS:           # a FASTA's or a table's index beside it
                if Path(f'{source}{index}').is_file():
                    shutil.copy2(f'{source}{index}', f'{target}{index}')
        return str(target) + sep + inner
    return value


def run(tests, assets, row, work):
    """(result or None, exception or None)."""
    recipes = assets / 'recipes'
    sys.path.insert(0, str(recipes))
    out = work / 'out'
    (work / 'tmp').mkdir(parents=True, exist_ok=True)
    job = {'inputs': place(row.get('inputs') or {}, tests, assets, work),
           'params': place(params_of(assets, row), tests, assets, work),
           'references': place(row.get('references') or {}, tests, assets, work),
           'tmp': str(work / 'tmp'), 'out_dir': str(out), 'result': str(work / 'result.json'),
           'nproc': row.get('nproc', 1)}
    (work / 'job.json').write_text(json.dumps(job))
    recipe = recipes / recipe_of(assets, row)
    try:
        with patch.object(sys, 'argv', [str(recipe), str(work / 'job.json')]):
            runpy.run_path(str(recipe), run_name='__main__')
    except Exception as error:      # a refusal is a result too
        return None, error
    return json.loads((work / 'result.json').read_text()), None


def outputs(result, work, assets, row):
    """{file name: DataFrame or facts}: the tables and files of a result as they are archived."""
    import cooler
    got = {}
    for kind in ('tables', 'files'):
        for key, value in (result.get(kind) or {}).items():
            src = Path(str(value).partition('::')[0])
            if src.suffix in ('.cool', '.mcool'):
                clr = cooler.Cooler(str(value) if '::' in str(value) else str(src))
                got[f'{key}.bins.tsv'] = clr.bins()[:]
                got[f'{key}.pixels.tsv'] = clr.pixels()[:]
            elif src.suffix in ('.tsv', '.bed', '.bedpe', '.txt'):
                got[f'{key}{src.suffix}'] = read_table(src)
            elif src.suffix == '.csv':
                got[f'{key}.csv'] = pd.read_csv(src)
            elif src.suffix == '.parquet':
                got[f'{key}.tsv'] = pd.read_parquet(src)
            elif src.suffix == '.json':
                got[f'{key}.json'] = json.loads(src.read_text())
            else:
                got[f'{key}.exists'] = src.exists()
    root = str(work.resolve())
    got['facts.json'] = json.loads(json.dumps(result.get('facts') or {}, default=str).replace(root, '<root>'))
    if row.get('measure'):
        got['records.json'] = records(assets, row, result)
    return got


def records(assets, row, result):
    """{gates, readings}: the measure's declared problems and readings on this call's outputs (one job), read by the
    runtime's own functions (hicrun.result.declared_problems, readings)."""
    import csv
    from types import SimpleNamespace
    from hicrun import result as rs
    spec = yaml.safe_load((assets / 'measures' / f"{row['measure']}.yaml").read_text())
    tables = {k: str(v).partition('::')[0] for k, v in (result.get('tables') or {}).items()}
    summary = tables.get((spec.get('summary') or {}).get('table'))
    rows = []
    if summary and Path(summary).is_file() and Path(summary).stat().st_size:
        with open(summary) as handle:
            rows = list(csv.DictReader(handle, delimiter='\t'))
    value = lambda v: rs.num(v) if rs.num(v) is not None else ('' if v is None else str(v))
    key = lambda k: ','.join(f'{a}={b}' for a, b in k)
    gates = [{'kind': g['kind'], 'object': g['object'], 'n': g.get('n'), 'of': g.get('of'), 'items': g.get('items') or []}
             for g in rs.declared_problems(spec, rows, params_of(assets, row))]
    job = SimpleNamespace(label='job', tables=tables, facts=result.get('facts') or {}, error='')
    out = []
    for item in rs.readings(spec, rows, [job], params=params_of(assets, row)):
        r = {'role': item['role'], 'name': item['name'], 'differs_by': item.get('differs_by') or '',
             'base': item.get('base') or '', 'rows': [[key(k), value(v)] for k, v in item['rows']]}
        if item['role'] == 'across':
            r['at'] = value(item.get('ref'))
            r['other_sign'] = {str(v): [key(k) for k, *_ in other] for v, (_, other) in item['opposite_at'].items()}
        else:
            r['basis'] = item['basis']
            if any(item.get('against') or ()):
                r['against'] = item['against']     # the number each value is read against, in its sentence
            r['other_sign'] = [key(k) for k, *_ in item['opposite']]
        out.append(r)
    return {'gates': gates, 'readings': out}


def read_table(path):
    """A table as text gives it; an empty file is an empty table."""
    try:
        return pd.read_csv(path, sep=',' if str(path).endswith('.csv') else '\t')
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def write(got, expected):
    if expected.exists():
        shutil.rmtree(expected)
    expected.mkdir(parents=True)
    for name, value in got.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(expected / name, sep='\t', index=False, float_format='%.10g')
        else:
            (expected / name).write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + '\n')


def prose(value):
    return isinstance(value, str) and (' ' in value.strip() or '/' in value or '<root>' in value)


NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def same_text(a, b, tol):
    """Two texts are the same when their words are and their numbers are within tolerance."""
    if a == b:
        return True
    if NUMBER.split(a) != NUMBER.split(b):
        return False
    x, y = NUMBER.findall(a), NUMBER.findall(b)
    return len(x) == len(y) and all(same_value(float(u), float(v), tol) for u, v in zip(x, y))


def same_value(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol['atol'] + tol['rtol'] * abs(b)
    if isinstance(a, str) and isinstance(b, str) and (prose(a) or prose(b)):
        return bool(a.strip()) == bool(b.strip())
    return a == b


def compare_facts(got, want, tol, where='facts', strict=False):
    """Facts (strict=False: the prose rule, SKIP_FACTS left out) or records (strict=True: every key, the same keys,
    texts by same_text)."""
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return [f'{where}: expected a mapping, got {got!r}'[:300]]
        diffs = [f'{where}.{key}: not expected' for key in got if strict and key not in want]
        for key, value in want.items():
            if key in SKIP_FACTS and not strict:
                continue
            if key not in got:
                diffs.append(f'{where}.{key}: missing')
            else:
                diffs += compare_facts(got[key], value, tol, f'{where}.{key}', strict)
        return diffs
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return [f'{where}: expected {len(want)} items, got {got!r}'[:300]]
        return [d for i, (g, w) in enumerate(zip(got, want)) for d in compare_facts(g, w, tol, f'{where}[{i}]', strict)]
    if strict and isinstance(got, str) and isinstance(want, str):
        same = same_text(got, want, tol)
    else:
        same = same_value(got, want, tol)
    return [] if same else [f'{where}: expected {want!r}, got {got!r}'[:300]]


def seeded_intervals(columns):
    """{(low, high): estimate column or None} of a table's seeded intervals: every `<stem>_block_low/_high` and
    `block_low/_high` pair (the chromosome-block intervals, _stats.block_interval and _spatial; estimate `<stem>` when
    the table has it) and the pairs of SEEDED."""
    columns = set(columns)
    out = {}
    for low in columns:
        stem = low[:-len('_low')] if low.endswith('_low') else None
        if stem is None or f'{stem}_high' not in columns:
            continue
        if stem == 'block' or stem.endswith('_block'):
            estimate = stem[:-len('_block')] if stem != 'block' else None
            out[(low, f'{stem}_high')] = estimate if estimate in columns else None
        elif stem in SEEDED:
            out[(low, f'{stem}_high')] = SEEDED[stem] if SEEDED[stem] in columns else None
    return out


def interval_state(low, high, estimate):
    """What a reading takes from a seeded interval: 'none' (an end missing), 'reversed' (low above high), else 'holds'
    or 'outside' its estimate ('interval' with no estimate)."""
    def number(x):
        try:
            x = float(x)
        except (TypeError, ValueError):
            return None
        return x if math.isfinite(x) else None
    low, high, estimate = number(low), number(high), number(estimate)
    if low is None or high is None:
        return 'none'
    if low > high + 1e-12 * max(1.0, abs(high)):
        return 'reversed'
    if estimate is None:
        return 'interval'
    return 'holds' if low <= estimate <= high else 'outside'


def compare_table(got, want, tol, name):
    import numpy as np
    if len(got) != len(want):
        return [f'{name}: {len(want)} rows expected, {len(got)} got']
    diffs = []
    seeded = seeded_intervals(want.columns)
    for (low, high), estimate in seeded.items():
        if low not in got.columns or high not in got.columns:
            diffs.append(f'{name}: column {low if low not in got.columns else high} missing')
            continue
        column = lambda t, c: t[c] if c and c in t.columns else [None] * len(t)
        a = [interval_state(*r) for r in zip(*(column(got, c) for c in (low, high, estimate)))]
        b = [interval_state(*r) for r in zip(*(column(want, c) for c in (low, high, estimate)))]
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y or x == 'reversed']
        if bad:
            i = bad[0]
            diffs.append(f'{name}: seeded interval {low}/{high}, {len(bad)} rows differ; first row {i}: expected '
                         f'{b[i]} ({want[low][i]!r} to {want[high][i]!r}), got {a[i]} ({got[low][i]!r} to '
                         f'{got[high][i]!r})')
    skip = {c for pair in seeded for c in pair}
    for col in want.columns:
        if col in skip:
            continue
        if col not in got.columns:
            diffs.append(f'{name}: column {col} missing')
            continue
        a, b = got[col].reset_index(drop=True), want[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            ok = np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, **tol)
        else:
            plain = lambda x: None if pd.isna(x) else x.item() if hasattr(x, 'item') else x
            ok = np.array([same_value(plain(x), plain(y), tol) for x, y in zip(a, b)], dtype=bool)
        if not ok.all():
            i = int(np.flatnonzero(~ok)[0])
            diffs.append(f'{name}: column {col}, {int((~ok).sum())} rows differ; first row {i}: expected {b[i]!r}, got {a[i]!r}')
    return diffs


BLOCK_TEXT = re.compile(rf'(?:({NUMBER.pattern}) \()?block interval ({NUMBER.pattern}) to ({NUMBER.pattern})')


def seeded_records(records):
    """records.json with each block interval of a basis written as its state (interval_state) against the value it
    follows: the reading's value of that row for the interval that opens the basis, the number before the bracket
    for a basis column's own interval (`p_share 0.3 (block interval 0.2 to 0.4)`)."""
    out = json.loads(json.dumps(records))
    for r in out.get('readings') or []:
        rows = r.get('rows') or []
        for i, text in enumerate(r.get('basis') or []):
            value = rows[i][1] if i < len(rows) else None
            r['basis'][i] = BLOCK_TEXT.sub(
                lambda m: (f'{m.group(1)} (' if m.group(1) else '') + 'block interval ' + interval_state(
                    m.group(2), m.group(3), m.group(1) if m.group(1) else value), text)
    return out


def compare(got, expected, tol):
    diffs = []
    want_names = sorted(p.name for p in expected.iterdir()) if expected.is_dir() else []
    for name in want_names:
        if name not in got:
            diffs.append(f'{name}: not written')
            continue
        path = expected / name
        if name == 'records.json':
            diffs += compare_facts(seeded_records(got[name]), seeded_records(json.loads(path.read_text())), tol,
                                   'records', True)
        elif name.endswith('.json'):
            diffs += compare_facts(got[name], json.loads(path.read_text()), tol, name[:-5])
        elif name.endswith('.exists'):
            if got[name] != json.loads(path.read_text()):
                diffs.append(f'{name}: expected {path.read_text().strip()}, got {got[name]!r}')
        else:
            want = read_table(path)
            have = got[name]
            # the archived table went through text: read the output the same way
            if isinstance(have, pd.DataFrame):
                import io
                buffer = io.StringIO()
                have.to_csv(buffer, sep='\t', index=False, float_format='%.10g')
                buffer.seek(0)
                have = pd.read_csv(buffer, sep='\t') if buffer.getvalue().strip() else pd.DataFrame()
            diffs += compare_table(have, want, tol, name)
    return diffs


def one(tests, row_id, work, record):
    """(passed, message) of one row."""
    assets = tests.parent
    row = load_row(tests, row_id)
    result, error = run(tests, assets, row, work)
    expected = tests / 'expected' / row_id
    if record and 'raises' not in row:
        if error is not None:
            return False, (f'{row_id}: the recipe raised {type(error).__name__}: {error}; give the row raises: '
                           f'{type(error).__name__} instead of expected files')
        write(outputs(result, work, assets, row), expected)
        return True, f'{row_id}: recorded {expected}'
    if 'raises' in row:
        if error is None or type(error).__name__ != row['raises']:
            return False, (f'{row_id}: expected the recipe to raise {row["raises"]}, got '
                           + (f'{type(error).__name__}: {error}' if error else 'a result'))
        return True, f'{row_id}: raised {row["raises"]} as expected'
    if error is not None:
        import traceback
        return False, ''.join(traceback.format_exception(type(error), error, error.__traceback__))
    if not expected.is_dir() or not any(expected.iterdir()):
        return False, f'{row_id}: no expected files in {expected} (record them with --record)'
    diffs = compare(outputs(result, work, assets, row), expected, {**TOL, **(row.get('tol') or {})})
    if diffs:
        return False, f'{row_id}: {len(diffs)} differences from {expected}\n' + '\n'.join(diffs[:40])
    return True, f'{row_id}: matches {expected}'


def main():
    """The rows one after another in this one container, each in a forked child (its own module state, its own
    log), after the libraries every recipe reads are imported once."""
    import importlib
    import os
    import time
    args = [a for a in sys.argv[1:] if a != '--record']
    record = len(args) < len(sys.argv) - 1
    tests, work, ids = Path(args[0]).resolve(), Path(args[1]).resolve(), args[2:]
    for name in ('numpy', 'pandas', 'scipy.stats', 'h5py', 'cooler', 'cooltools'):
        try:
            importlib.import_module(name)
        except ImportError:
            pass
    sys.path.insert(0, str(tests.parent / 'recipes'))
    results = {}
    for row_id in ids:
        folder = work / row_id.replace('/', '__')
        folder.mkdir(parents=True)
        start = time.time()
        pid = os.fork()
        if pid == 0:
            log = os.open(folder / 'log.txt', os.O_WRONLY | os.O_CREAT)
            os.dup2(log, 1)
            os.dup2(log, 2)
            try:
                passed, message = one(tests, row_id, folder / 'work', record)
            except BaseException:
                import traceback
                passed, message = False, traceback.format_exc()
            (folder / 'status.json').write_text(json.dumps({'passed': passed, 'message': message}))
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        os.waitpid(pid, 0)
        status = folder / 'status.json'
        results[row_id] = (json.loads(status.read_text()) if status.is_file() else
                           {'passed': False, 'message': f'{row_id}: the row stopped without a status'})
        results[row_id].update(seconds=round(time.time() - start, 2), log=str(folder / 'log.txt'))
        print(('PASS ' if results[row_id]['passed'] else 'FAIL ') + row_id, flush=True)
    (work / 'results.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()

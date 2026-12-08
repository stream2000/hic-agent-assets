"""cases.yaml: one test per group of rows (one image, one group of the table: the part of a row id before the slash).
A group's rows run one after another in a single container (replay.py, each row in its own forked process) and the
groups run side by side: starting a container and importing the libraries costs more than most rows, and one
container serves its rows best one at a time (squashfuse). Each row passes or fails on its own: a failing group names
its failing rows with their differences. -k <group> selects groups; --row <id> (repeatable) selects rows."""
import csv
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from conftest import run_image

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS.parent
ROWS = yaml.safe_load((TESTS / 'cases.yaml').read_text())


def image_of(row):
    """The row's image (`image:`, else its measure's), or its substitute in the light arm (conftest.run_image)."""
    measure = row.get('measure') or row['recipe']
    if row.get('image'):
        return run_image(row['image'], [measure])
    return run_image(yaml.safe_load((ASSETS / 'measures' / f"{row['measure']}.yaml").read_text())['image'], [measure])


GROUPS = {}
for _row in ROWS:
    GROUPS.setdefault((_row['id'].split('/')[0], image_of(_row)), []).append(_row)
_NAMES = [g if sum(k == g for k, _ in GROUPS) == 1 else f'{g}-{image}' for g, image in GROUPS]


@pytest.mark.parametrize('key', list(GROUPS), ids=_NAMES)
def test_case(key, in_image, tmp_path, pytestconfig):
    wanted = pytestconfig.getoption('row')
    rows = [r for r in GROUPS[key] if not wanted or r['id'] in wanted]
    if not rows:
        pytest.skip('no selected row in this group')
    record = pytestconfig.getoption('record')
    argv = [str(TESTS / 'replay.py'), str(TESTS), str(tmp_path), *(r['id'] for r in rows)] + (['--record'] if record else [])
    done = in_image(key[1], argv, writable=[TESTS / 'expected'] if record else [])
    path = tmp_path / 'results.json'
    assert path.is_file(), f'the container gave no results\n{(done.stdout + done.stderr)[-6000:]}'
    results = json.loads(path.read_text())
    failed = []
    for row in rows:
        result = results.get(row['id']) or {'passed': False, 'message': f"{row['id']}: no result", 'log': ''}
        if not result['passed']:
            log = Path(result['log']) if result['log'] else None
            failed.append(result['message'] + (f'\n--- log of {row["id"]} ---\n' + log.read_text()[-3000:]
                                               if log and log.is_file() else ''))
    assert not failed, f'{len(failed)} of {len(rows)} rows failed:\n\n' + '\n\n'.join(failed)


def test_ids_unique():
    ids = [r['id'] for r in ROWS]
    assert len(ids) == len(set(ids)), sorted(i for i in ids if ids.count(i) > 1)


def test_expected_files_have_rows():
    """Every archived output and every data folder belongs to a row (nothing left behind when a row is removed)."""
    ids = {r['id'] for r in ROWS if 'raises' not in r}
    stray = [str(p.relative_to(TESTS / 'expected')) for p in (TESTS / 'expected').glob('*/*') if p.is_dir()
             and str(p.relative_to(TESTS / 'expected')) not in ids]
    assert not stray, stray
    groups = {r["id"].split("/")[0] for r in ROWS}
    unused = [p.name for p in (TESTS / 'data').iterdir() if p.name not in groups]
    assert not unused, unused


def test_rows_have_expected_files():
    """A row without raises compares with archived files: a row with none would pass on anything."""
    bare = [r['id'] for r in ROWS if 'raises' not in r
            and not any(p.is_file() for p in (TESTS / 'expected' / r['id']).glob('*'))]
    assert not bare, bare


def folder_sha256(folder):
    """The hash RECORD.tsv keeps of a folder: sha256 over its files in sorted order, each as its path (relative to the
    folder), a NUL byte and its bytes; the first 16 hex digits; '-' for no folder."""
    if not folder.is_dir():
        return '-'
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob('*') if p.is_file()):
        h.update(str(path.relative_to(folder)).encode() + b'\0' + path.read_bytes())
    return h.hexdigest()[:16]


def test_expected_as_referenced():
    """Every group's archived outputs and inputs are the ones its reference compared with the standard tool
    (references/RECORD.tsv): re-recording the outputs without running the reference again turns this red. A
    group of cases.yaml has a line there."""
    lines = list(csv.DictReader((TESTS / 'references' / 'RECORD.tsv').open(), delimiter='\t'))
    changed = [f"{r['group']} {kind}: RECORD {r[kind]}, now {folder_sha256(TESTS / folder / r['group'])}"
               for r in lines for kind, folder in (('expected_sha256', 'expected'), ('data_sha256', 'data'))
               if folder_sha256(TESTS / folder / r['group']) != r[kind]]
    assert not changed, changed
    missing = sorted({r['id'].split('/')[0] for r in ROWS} - {r['group'] for r in lines})
    assert not missing, missing

"""cases.yaml: one test per group of rows (one image, one group of the table: the part of a row id before the slash).
A group's rows run one after another in a single container (replay.py, each row in its own forked process) and the
groups run side by side: starting a container and importing the libraries costs more than most rows, and one
container serves its rows best one at a time (squashfuse). Each row passes or fails on its own: a failing group names
its failing rows with their differences. -k <group> selects groups; --row <id> (repeatable) selects rows."""
import json
from pathlib import Path

import pytest
import yaml

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS.parent
ROWS = yaml.safe_load((TESTS / 'cases.yaml').read_text())


def image_of(row):
    if row.get('image'):
        return row['image']
    return yaml.safe_load((ASSETS / 'measures' / f"{row['measure']}.yaml").read_text())['image']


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

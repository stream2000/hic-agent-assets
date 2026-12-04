"""cases.yaml: one test per row. The row's recipe runs in its measure's registered image on the row's small input, and
its outputs are compared with the archived ones (replay.py)."""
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


@pytest.mark.parametrize('row', ROWS, ids=[r['id'] for r in ROWS])
def test_case(row, in_image, tmp_path, pytestconfig):
    argv = [str(TESTS / 'replay.py'), str(TESTS), row['id'], str(tmp_path / 'work')]
    if pytestconfig.getoption('record'):
        argv.append('--record')
    done = in_image(image_of(row), argv)
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]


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

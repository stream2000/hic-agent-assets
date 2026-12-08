"""tests/references/check_*.py, one container each, only with --references: the release run
(scripts/test/integration.sh <images> <core> --references). A script runs in the image its measures run in today
(their `image:`; a recipe of no measure, compare.py, in custardpy-3.6.1, the runtime's default image), or their
substitute in the light arm (HICRUN_PREFER_LIGHT_IMAGES=1, conftest.run_image); RECORD.tsv keeps the image the
reference was made in. A script whose
comparison tool is only in another image names it on a line `# image: <name>` (check_dlr.py: HOMER). Each script made the
reference of a group of cases.yaml once; running it again before every release shows that it still runs on the current
recipes and images, so the record it left stays one that can be made again. A script that fails is a reference that no
longer runs: mend the script (the recipe changed on purpose) or the recipe."""
import csv
import re
from pathlib import Path

import pytest
import yaml

from conftest import run_image

TESTS = Path(__file__).resolve().parent
DEFAULT_IMAGE = 'custardpy-3.6.1'      # hicrun.run.DEFAULT_IMAGE: compare.py and other recipes of no measure


def _image_today(record):
    named = re.search(r'^# image: (\S+)', (TESTS / record['reference']).read_text(), re.M)
    if named:
        return named.group(1)
    images = set()
    measures = [m for m in (m.strip() for m in record['measures'].replace(';', ',').split(',')) if m]
    for name in measures:
        definition = TESTS.parent / 'measures' / f'{name}.yaml'
        images.add(yaml.safe_load(definition.read_text())['image'] if definition.is_file() else DEFAULT_IMAGE)
    return run_image(images.pop(), measures) if len(images) == 1 else record['image']


RECORDS = list(csv.DictReader((TESTS / 'references' / 'RECORD.tsv').open(), delimiter='\t'))
IMAGES = {TESTS / r['reference']: _image_today(r) for r in RECORDS}
REFERENCES = sorted((TESTS / 'references').glob('check_*.py'))


def test_references_recorded():
    """Every reference script has its line in RECORD.tsv, with one image."""
    assert set(REFERENCES) <= set(IMAGES), sorted(str(s) for s in set(REFERENCES) - set(IMAGES))


@pytest.mark.parametrize('script', REFERENCES, ids=[s.stem[len('check_'):] for s in REFERENCES])
def test_reference(script, in_image, tmp_path, pytestconfig):
    if not pytestconfig.getoption('references'):
        pytest.skip('reference scripts run with --references (before a release)')
    done = in_image(IMAGES[script], [str(script), str(tmp_path)])
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]

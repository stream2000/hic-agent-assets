"""tests/references/check_*.py, one container each, in the image references/RECORD.tsv records for the script, only
with --references: the release run (scripts/test/integration.sh <images> <core> --references). Each script made the
reference of a group of cases.yaml once; running it again before every release shows that it still runs on the current
recipes and images, so the record it left stays one that can be made again. A script that fails is a reference that no
longer runs: mend the script (the recipe changed on purpose) or the recipe."""
import csv
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
IMAGES = {TESTS / r['reference']: r['image']
          for r in csv.DictReader((TESTS / 'references' / 'RECORD.tsv').open(), delimiter='\t')}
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

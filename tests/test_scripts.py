"""tests/scripts/check_*.py, one container each (in custardpy-3.6.1, or the image a `# image: <name>` line names):
the checks that are not rows of cases.yaml. They are the decision-point checks and those that read the sentences a
result prints (both wait for the general form of a decision point), and the checks of a helper that replaces a
standard routine with a faster one (_split's in-memory ICE, the insulation range-sum kernel) or that has no recipe call
of its own (chromosome scopes, gene formats, pooling, the .hic conversion's failures)."""
import re
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parent / 'scripts').glob('check_*.py'))


def image_of(script):
    found = re.search(r'^# image: (\S+)$', script.read_text(), re.M)
    return found.group(1) if found else 'custardpy-3.6.1'


@pytest.mark.parametrize('script', SCRIPTS, ids=[s.stem[len('check_'):] for s in SCRIPTS])
def test_script(script, in_image, tmp_path):
    done = in_image(image_of(script), [str(script), str(tmp_path)])
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]

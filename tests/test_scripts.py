"""tests/scripts/check_*.py, one container each (in custardpy-3.6.1, the image the runtime runs most recipes in, or
the image a `# image: <name>` line names; in the light arm, HICRUN_PREFER_LIGHT_IMAGES=1, its substitute):
the checks that cannot be rows of cases.yaml. Three check the records a query gives (boundary_comparison,
compartment_page for _compartments.py, compartment_segment_change): a query composes other measures' calls, stubbed
here with fixed tables, which a row (one recipe on its inputs) cannot do. track_peaks runs in the macs3 image and
dihmm_track (the DI track DI-HMM hands over, read by site_track_profile) in the hmmlearn image, which have no PyYAML to
read a row. The others check a helper that replaces a standard routine with a faster one (_split's
in-memory ICE, the insulation range-sum kernel) or that has no recipe call of its own (block intervals, chromosome
scopes, gene formats, loop-list formats (a Fit-Hi-C list made by its own merge-filter), pooling, the .hic
conversion's failures, empty loop calls, stripe bands, subcompartment retention, the TADCompare wrapper's scope and
parts with R stubbed). tadcompare_real runs that wrapper with R in its image."""
import re
from pathlib import Path

import pytest

from conftest import run_image

SCRIPTS = sorted((Path(__file__).resolve().parent / 'scripts').glob('check_*.py'))


def image_of(script):
    found = re.search(r'^# image: (\S+)$', script.read_text(), re.M)
    return run_image(found.group(1) if found else 'custardpy-3.6.1')


@pytest.mark.parametrize('script', SCRIPTS, ids=[s.stem[len('check_'):] for s in SCRIPTS])
def test_script(script, in_image, tmp_path):
    done = in_image(image_of(script), [str(script), str(tmp_path)])
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]

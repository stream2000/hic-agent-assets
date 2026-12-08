"""The asset set's integration tests: every test runs in a registered image, one container each: with Apptainer (the
SIF files of --images), or with Docker or Podman when HICRUN_ENGINE names one (the core's hicrun.fetch loads each image
on first use, its archive passing through --images, and hicrun.engine builds the command, as for a user's job).

Run them with scripts/test/integration.sh <images> <core> [pytest options] (it passes --images and --core); pytest-xdist
runs the containers side by side. One container a test, because an image is mounted with squashfuse (single-threaded,
one daemon a container): tests sharing one container queue on that one daemon.

Each test runs in the image its measures name (the evaluated configuration). With HICRUN_PREFER_LIGHT_IMAGES=1, the
runtime's switch, a test runs instead in the image declaring `same_results_as` that image for all its measures (run_image):
the substitute arm, which shows the equivalence images.yaml registers."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS.parent
ENGINE = os.environ.get('HICRUN_ENGINE') or 'apptainer'
LIGHT = (os.environ.get('HICRUN_PREFER_LIGHT_IMAGES') or '').strip().lower() in ('1', 'true', 'yes', 'on')


def run_image(name, measures=None):
    """The image a test of `measures` (measure names, or recipe file names) runs in: `name`, or in the substitute arm
    (LIGHT) the image whose same_results_as names `name` and lists every one of them (None: a script of no single
    measure, as hicrun.fetch.substitute reads a header)."""
    if not LIGHT:
        return name
    wanted = None if measures is None else {m.removesuffix('.py') for m in measures}
    for other, spec in yaml.safe_load((ASSETS / 'images.yaml').read_text()).items():
        same = spec.get('same_results_as') or {}
        if same.get('image') == name and (wanted is None or wanted <= set(same.get('measures') or ())):
            return other
    return name


def pytest_addoption(parser):
    parser.addoption('--images', default=os.environ.get('HICAGENT_IMAGES'), help='the folder of the registered SIF images')
    parser.addoption('--core', default=os.environ.get('LABRUN_CODE'), help='a hicagent checkout (its src/ is on PYTHONPATH)')
    parser.addoption('--record', action='store_true',
                     help='write the outputs of the selected rows as their expected files instead of comparing')
    parser.addoption('--row', action='append', default=[], help='run only this row of cases.yaml (repeatable)')
    parser.addoption('--references', action='store_true',
                     help='also run the reference scripts of tests/references/ (the release run: test_references.py)')


@pytest.fixture(scope='session')
def images(pytestconfig):
    """{name: (sif path, python)} of images.yaml."""
    root = pytestconfig.getoption('images')
    if not root:
        pytest.exit('give --images <folder of the registered SIF images> (scripts/test/integration.sh does)', 2)
    root = Path(os.path.expanduser(root)).resolve()
    registry = yaml.safe_load((ASSETS / 'images.yaml').read_text())
    return {name: (root / spec['local'], spec.get('python')) for name, spec in registry.items()}


@pytest.fixture(scope='session')
def core(pytestconfig):
    path = pytestconfig.getoption('core')
    if not path:
        pytest.exit('give --core <hicagent checkout> (scripts/test/integration.sh does)', 2)
    return Path(path).resolve()


@pytest.fixture
def in_image(images, core, tmp_path):
    """in_image(image name, argv, folder=tmp_path) -> CompletedProcess: argv run in the image with the asset set and
    the core's src read-only, `folder` as the writable working directory and the `writable` folders writable too."""
    def run(name, argv, folder=None, writable=()):
        tmp = folder or tmp_path
        sif, python = images[name]
        env = ','.join([f'PYTHONPATH={core}/src', 'PYTHONDONTWRITEBYTECODE=1', 'OPENBLAS_NUM_THREADS=1',
                        'OMP_NUM_THREADS=1', f'MPLCONFIGDIR={tmp}/mpl', 'NUMBA_DISABLE_JIT=1'])
        if ENGINE != 'apptainer':
            if str(core / 'src') not in sys.path:
                sys.path.insert(0, str(core / 'src'))
            os.environ.update(HICRUN_ASSETS=str(ASSETS), HICRUN_IMAGES=str(sif.parent))
            from hicrun import engine, fetch
            command = engine.run_argv(str(fetch.ensure_image(name, progress=False)), [python or 'python', *argv],
                                      read=[ASSETS, core / 'src'], write=[tmp, *writable], workdir=tmp,
                                      env=dict(item.split('=', 1) for item in env.split(',')))
            return subprocess.run(command, capture_output=True, text=True)
        command = ['apptainer', '-q', 'exec', '--containall', '--no-home', '--pwd', str(tmp),
                   '-B', f'{ASSETS}:{ASSETS}:ro', '-B', f'{core}/src:{core}/src:ro', '-B', f'{tmp}:{tmp}', *[a for w in writable for a in ('-B', f'{w}:{w}')],
                   '--env', env, str(sif), python or 'python', *argv]
        return subprocess.run(command, capture_output=True, text=True)
    return run


def pytest_collection_modifyitems(items):
    """The longest first (the replicate QC row, then the scripts), so the workers end together."""
    order = {'replicate_reproducibility': 0, 'ice_in_memory': 1, 'anchor_partners': 1, 'site_pair_sets': 1}
    script = ('test_scripts', 'test_references')
    items.sort(key=lambda item: order.get(item.nodeid.split('[')[-1].rstrip(']'),
                                          2 if any(s in item.nodeid for s in script) else 3))

"""The asset set's integration tests: every test runs in a registered image (apptainer), one container each.

Run them with scripts/test/integration.sh <images> <core> [pytest options] (it passes --images and --core); pytest-xdist
runs the containers side by side. One container a test, because an image is mounted with squashfuse (single-threaded,
one daemon a container): tests sharing one container queue on that one daemon."""
import os
import subprocess
from pathlib import Path

import pytest
import yaml

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS.parent


def pytest_addoption(parser):
    parser.addoption('--images', default=os.environ.get('HICAGENT_IMAGES'), help='the folder of the registered SIF images')
    parser.addoption('--core', default=os.environ.get('LABRUN_CODE'), help='a hicagent checkout (its src/ is on PYTHONPATH)')
    parser.addoption('--record', action='store_true',
                     help='write the outputs of the selected rows as their expected files instead of comparing')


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
    """in_image(image name, argv) -> CompletedProcess: argv run in the image with the asset set and the core's src
    read-only and tmp_path as the writable working directory."""
    def run(name, argv):
        sif, python = images[name]
        env = ','.join([f'PYTHONPATH={core}/src', 'PYTHONDONTWRITEBYTECODE=1', 'OPENBLAS_NUM_THREADS=1',
                        'OMP_NUM_THREADS=1', f'MPLCONFIGDIR={tmp_path}/mpl', 'NUMBA_DISABLE_JIT=1'])
        command = ['apptainer', '-q', 'exec', '--containall', '--no-home', '--pwd', str(tmp_path),
                   '-B', f'{ASSETS}:{ASSETS}:ro', '-B', f'{core}/src:{core}/src:ro', '-B', f'{tmp_path}:{tmp_path}',
                   '--env', env, str(sif), python or 'python', *argv]
        return subprocess.run(command, capture_output=True, text=True)
    return run


def pytest_collection_modifyitems(items):
    """The scripts first: several take tens of seconds, the rows a few each, so the workers end together."""
    items.sort(key=lambda item: 0 if 'test_scripts' in item.nodeid or 'replicate_reproducibility' in item.nodeid else 1)

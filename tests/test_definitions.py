"""tests/definitions/check_*.py on the host: the definition files read as the runtime reads them (keywords and steps,
parameter guidance, decision fields, column descriptions). No image: they read YAML through hicrun's catalog."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parent / 'definitions').glob('check_*.py'))


@pytest.mark.parametrize('script', SCRIPTS, ids=[s.stem[len('check_'):] for s in SCRIPTS])
def test_definitions(script, core, tmp_path):
    env = {**os.environ, 'PYTHONPATH': f'{core}/src', 'PYTHONDONTWRITEBYTECODE': '1'}
    done = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]

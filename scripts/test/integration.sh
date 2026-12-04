#!/usr/bin/env bash
# The asset set's tests (tests/, pytest), each in its registered image:
#
#   scripts/test/integration.sh <images> <core checkout> [pytest options]
#
#   tests/test_cases.py    the rows of tests/cases.yaml (a recipe on a small input against its archived outputs), one
#                          container per group of rows, each row judged on its own; a measure row also
#                          compares the records its definition hands over (records.json)
#   tests/test_scripts.py  the scripts of tests/scripts/ (checks that cannot be rows: queries on stubbed steps,
#                          helpers with no recipe call of their own), one container each
#   tests/test_definitions.py  the definition files (keywords, parameter guidance, decision fields, columns), on the host
#   tests/test_references.py   with --references only (before a release): the reference scripts of tests/references/,
#                          one container each, so every archived reference can still be made again
#
# A change runs the tests of what it touched, by name: -k 'decay or e1_inputs' (groups and scripts), --row <id> (rows).
# The whole set is the integration test, run before a real evaluation run is launched and, with --references, before a
# release.
# --record --row <id> writes a row's outputs as its expected files (after comparing them with the standard tool;
# tests/cases.yaml says how to add a row).
# Needs the HiCAgent Conda environment (pytest, pytest-xdist, PyYAML) and apptainer. The tests run side by side: up to
# half the host's threads (TESTS_JOBS sets the number). Scratch: pytest's --basetemp under $TMPDIR (labrun sets it).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
assets=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
images=${1:?$0 needs the directory with the registered SIF images}
core=${2:?$0 needs the hicagent repository root}
shift 2
jobs=${TESTS_JOBS:-$(($(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) / 2))}
((jobs >= 1)) || jobs=1
base=$(mktemp -d "${TMPDIR:-$HOME/scratch}/asset-tests.XXXXXX")
cd "$assets"
exec python -m pytest -c tests/pytest.ini --rootdir "$assets" -n "$jobs" --dist worksteal --basetemp "$base/t" --images="$images" --core="$core" "$@"

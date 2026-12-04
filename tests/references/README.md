# References of the recipe tests

Each script here computed a measure's outputs on the small inputs of `tests/data/<group>/` once and compared them with
a standard tool or a hand computation (`RECORD.tsv`: the rows of `tests/cases.yaml` it covers, what it compared with,
the image, the commits and the hashes of the inputs and the archived outputs). The outputs it passed are archived under
`tests/expected/<group>/`, and `tests/test_cases.py` compares every later run of the recipes with them; these scripts
are kept as the record of how the reference was made, not run with the tests.

To make a reference again (after a recipe's numbers change on purpose), run the script in its image the way
`tests/test_scripts.py` runs a script (a writable folder as its one argument; `_fixture.py` is the one in
`tests/scripts/`), then write the rows' new outputs with `scripts/test/integration.sh <images> <core> --record -k
<group>` (or `--row <id>` for one row) and update the group's line here.

Two references still run with every test run, because they check a helper that replaces a standard routine with a
faster one over a grid of settings: `tests/scripts/check_ice_in_memory.py` (cooler's ICE passes held in memory) and
`tests/scripts/check_insulation_kernel.py` (the insulation range-sum kernel against cooltools).

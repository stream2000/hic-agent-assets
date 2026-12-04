# References of the recipe tests

Each script here computed a measure's outputs on the small inputs of `tests/data/<group>/` once and compared them with
a standard tool or a hand computation (`RECORD.tsv`: the rows of `tests/cases.yaml` it covers, what it compared with,
the image, the commits and the hashes of the inputs and the archived outputs). The outputs it passed are archived under
`tests/expected/<group>/`, and `tests/test_cases.py` compares every later run of the recipes with them; these scripts
are kept as the record of how the reference was made, not run with the tests. The hashes in `RECORD.tsv` are sha256 over
the folder's files in sorted order, each as its path relative to the folder, a NUL byte and its bytes (the first 16 hex
digits; `-` for no folder). `test_expected_as_referenced` checks them: outputs recorded again without the reference
run again turn it red, and the group's line is written again only with a new reference run.

To make a reference again (after a recipe's numbers change on purpose), run the script in its image the way
`tests/test_scripts.py` runs a script (a writable folder as its one argument; `_fixture.py` is the one in
`tests/scripts/`), then write the rows' new outputs with `scripts/test/integration.sh <images> <core> --record -k
<group>` (or `--row <id>` for one row) and update the group's line here.

Two references still run with every test run, because they check a helper that replaces a standard routine with a
faster one over a grid of settings: `tests/scripts/check_ice_in_memory.py` (cooler's ICE passes held in memory) and
`tests/scripts/check_insulation_kernel.py` (the insulation range-sum kernel against cooltools).

Besides the recipe's files, a measure row archives `records.json`: the records its definition hands over on those
outputs, as the runtime makes them (`hicrun.result.declared_problems` and `readings`): the gates (kind, object, the
items and their count), and per reading its role, the column, what it differs by, its base and the values it reads. A
change to a definition that moves a gate or a reading shows there. Some references also assert the wording of the
result's sentences (`on_these_data`, notes); those asserts are kept as written when the reference was made and are not
tested: the rows compare sentences only as there or not.

One expected output is the replay's, not the reference's: `compartment_anchors/trans`. cooltools' trans eigenvector
pads the cis blocks with draws from numpy's global generator; the recipe seeds it before the cis eigenvectors, so a
call is the same every time, but the script made several calls in one process and its trans row followed the draws of
the calls before it. The replay runs the row alone (the same on every run); the script's value differs in the
trans eigenvector's padding only.

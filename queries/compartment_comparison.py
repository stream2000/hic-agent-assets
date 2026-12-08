"""compartment_comparison: both A/B compartment questions in one call (see compartment_comparison.yaml): the switching
and the segregation on one setup (the steps they share are one job each) and one decision page (one line of the regions whose
compared axes are different structures, one parts section). Host-side Python only: the code is the two queries' and _compartments.py's."""
import importlib.util
from pathlib import Path

NAME = 'compartment_comparison'
_spec = importlib.util.spec_from_file_location('hicrun_query__compartments', Path(__file__).with_name('_compartments.py'))
cx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cx)


def run(hic, ds, params, folder):
    s = cx.setup(hic, ds, params, NAME)
    s, a, rows_a, comp_a = cx.load('compartment_switching').compose(hic, ds, params, folder, NAME, s)
    s, b, rows_b, comp_b = cx.load('compartment_segregation').compose(hic, ds, params, folder, NAME, s)
    rows = {}
    for r in rows_a + rows_b:
        rows.setdefault(r['sample'], {}).update({k: v for k, v in r.items() if v not in (None, '')
                                                 or k not in rows.get(r['sample'], {})})
    rows = list(rows.values())
    cx.write_values(folder, rows)
    comparisons = {**comp_a, **comp_b}
    results = {**a, **b, 'comparisons': comparisons}
    return cx.page_result(hic, NAME, folder, ds, params, s, results, rows, comparisons, segregation=True)

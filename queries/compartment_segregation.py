"""compartment_segregation: the verified composition (see compartment_segregation.yaml). Host-side Python only: the
steps, the per-sample values and the decision page are the code the compartment queries share (_compartments.py);
every number comes from a measure's recipe in its image or from hicrun.compare."""
import importlib.util
from pathlib import Path

NAME = 'compartment_segregation'
_spec = importlib.util.spec_from_file_location('hicrun_query__compartments', Path(__file__).with_name('_compartments.py'))
cx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cx)


def compose(hic, ds, params, folder, query=NAME, s=None):
    """(s, results, rows, comparisons) of the segregation: setup()'s steps, the class sets and their strength and
    contact ratio (segregation_steps), the per-sample values and their comparisons."""
    folder.mkdir(parents=True, exist_ok=True)
    s = s or cx.setup(hic, ds, params, query)
    steps = cx.segregation_steps(hic, ds, s, params, query)
    results = {**cx.steps_of(s), **steps}
    rows = list(cx.segregation_rows(ds, s, steps).values())
    metrics = [m for m in cx.SEGREGATION_METRICS if m not in (*cx.STRENGTH_STEPS, cx.FIXED_HELD)
               and any(cx._f(r.get(m)) is not None for r in rows)]
    strata = cx.strata_of(params)
    comparisons = cx.compare_all(hic, ds, rows, metrics, s['ref'], s['cond'], s['others'], s['ok'], strata)
    comparisons.update({k: cx.compare_strength(hic, ds, steps[k], s, strata, k) for k in cx.STRENGTH_STEPS})
    held = cx.compare_held_out(hic, ds, rows, s, strata)
    if held is not None:
        comparisons[cx.FIXED_HELD] = held
    results['comparisons'] = comparisons
    return s, results, rows, comparisons


def run(hic, ds, params, folder):
    s, results, rows, comparisons = compose(hic, ds, params, folder)
    cx.write_values(folder, rows)
    return cx.page_result(hic, NAME, folder, ds, params, s, results, rows, comparisons, switching=False,
                          segregation=True)

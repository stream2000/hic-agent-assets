"""compartment_switching: the verified composition (see compartment_switching.yaml). Host-side Python only: the steps,
the per-sample values and the decision page are the code the compartment queries share (_compartments.py); every
number comes from a measure's recipe in its image or from hicrun.compare."""
import importlib.util
from pathlib import Path

NAME = 'compartment_switching'
_spec = importlib.util.spec_from_file_location('hicrun_query__compartments', Path(__file__).with_name('_compartments.py'))
cx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cx)

def compose(hic, ds, params, folder, query=NAME, s=None):
    """(s, results, rows, comparisons) of the switching: setup()'s steps, the profiles plot, the class transition table
    (compartment_quartile_classes of each map against the reference baseline), the per-sample values against the
    reference samples and the label exchanges; where the condition's E1 shares too little with the reference, the
    saddle strength on the reference's fixed classes instead of switches."""
    folder.mkdir(parents=True, exist_ok=True)
    s = s or cx.setup(hic, ds, params, query)
    results = cx.steps_of(s)
    results['profiles'] = cx._check(hic, 'compartment_profiles', hic.measure(
        'compartment_profiles', ds, samples=s['ok'], tracks=s['e1'], reference=s['base_ref'],
        chrom=params.get('profile_chrom', 'first')), query)
    # the class transition table: each map's quartile classes against the reference's pooled-map classes
    transitions = hic.measure('compartment_quartile_classes', ds, samples=s['ok'], track=s['e1'], reference=s['base_ref'])
    results['transitions'] = s['transitions'] = cx._check(hic, 'compartment_quartile_classes', transitions, query)
    table = cx.switching_rows(ds, s)
    comparisons = {}
    if cx.all_collapsed(s):
        results['strength_baseline'] = strength_baseline = cx._check(hic, 'compartment_strength', hic.measure(
            'compartment_strength', ds, samples=s['ref_s'] + s['cond_s'], track=s['base_ref'],
            label='baseline', **s['common']), query)
        for r in strength_baseline.values():
            if r['sample'] in table:
                table[r['sample']]['strength_baseline'] = r.get('strength_product', '')
        comparisons['strength_baseline'] = cx.compare_strength(hic, ds, strength_baseline, s, cx.strata_of(params),
                                                               'strength_baseline')
        results.update(cx.reference_held_out(hic, ds, s, query))
        cx.put_held_out(s, table, results)
        held = cx.compare_held_out(hic, ds, list(table.values()), s, cx.strata_of(params))
        if held is not None:
            comparisons[cx.FIXED_HELD] = held
    rows = list(table.values())
    results['comparisons'] = comparisons
    return s, results, rows, comparisons


def run(hic, ds, params, folder):
    s, results, rows, comparisons = compose(hic, ds, params, folder)
    cx.write_values(folder, rows)
    return cx.page_result(hic, NAME, folder, ds, params, s, results, rows, comparisons)

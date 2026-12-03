"""compartment_switching: the verified composition (see compartment_switching.yaml). Host-side Python only: the steps,
the per-sample values and the decision page are the code the compartment queries share (_compartments.py); every
number comes from a measure's recipe in its image or from hicrun.compare."""
import importlib.util
from pathlib import Path

NAME = 'compartment_switching'
_spec = importlib.util.spec_from_file_location('hicrun_query__compartments', Path(__file__).with_name('_compartments.py'))
cx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cx)

METRICS = ('r_to_ref_samples', 'switched_to_ref_samples', 'direction_to_ref_samples')


def compose(hic, ds, params, folder, query=NAME, s=None):
    """(s, results, rows, comparisons) of the switching: setup()'s steps, the profiles plot, the per-sample values
    against the reference samples and their comparisons; where the condition's E1 shares too little with the reference, the
    saddle strength on the reference's fixed classes instead of switches."""
    folder.mkdir(parents=True, exist_ok=True)
    s = s or cx.setup(hic, ds, params, query)
    results = cx.steps_of(s)
    results['profiles'] = cx._check(hic, 'compartment_profiles', hic.measure(
        'compartment_profiles', ds, samples=s['ok'], tracks=s['e1'], reference=s['base_ref'],
        chrom=params.get('profile_chrom', 'first')), query)
    table = cx.switching_rows(ds, s)
    metrics = list(METRICS)
    if cx.all_collapsed(s):
        results['strength_baseline'] = strength_baseline = cx._check(hic, 'compartment_strength', hic.measure(
            'compartment_strength', ds, samples=s['ref_s'] + s['cond_s'], track=s['base_ref'], grouping='baseline',
            label='baseline', **s['common']), query)
        for r in strength_baseline.values():
            if r['sample'] in table:
                table[r['sample']]['strength_baseline'] = r.get('strength', '')
        metrics.append('strength_baseline')
    rows = list(table.values())
    comparisons = cx.compare_all(hic, ds, rows, metrics, s['ref'], s['cond'], s['others'], s['ok'], cx.strata_of(params))
    results['comparisons'] = comparisons
    return s, results, rows, comparisons


def run(hic, ds, params, folder):
    s, results, rows, comparisons = compose(hic, ds, params, folder)
    cx.write_values(folder, rows)
    return cx.page_result(hic, NAME, folder, ds, params, s, results, rows, comparisons)

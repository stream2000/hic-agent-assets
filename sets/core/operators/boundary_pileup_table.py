"""Summary verb: the boundary-centred insulation pileup and its variance, per sample and per condition.

Reads site_pileup's two tables on a fixed boundary set (the strength of each sample's mean pileup, and the strength at
each site's own window) and gives, per sample: the pileup strength (coolpup.py insulation strength of the mean O/E
pileup; > 1 = the boundary separates the contacts on its two sides), the variance across the sites of the per-site
strength (and its standard deviation, median and sites read), and the change against the reference condition
(strength ratio, variance ratio). A sample that took part in calling the positions (the reference samples of a
self-called set; a sample whose own calls are in a held-out set, as replicates calling for one another or a reference
sample with no other caller) is flagged `self_called_boundaries`: the strength read there is biased high (the per-caller
depth of held_out_boundary_depth is the unbiased reading when replicates call for one another). The condition rows (sample empty) are the mean over their samples."""
import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

SELF_CALLED = 'self_called_boundaries'
COLUMNS = ['condition', 'sample', 'boundary_source', 'n_sites', 'n_eligible', 'pileup_strength', 'pileup_strength_over_control',
           'site_variance', 'site_sd', 'site_median', 'reference_site_variance', 'variance_ratio_to_reference',
           'strength_ratio_to_reference', 'calling_samples', 'flags']


def mean_of(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def run(ctx, inputs, params):
    values = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True)
    summary = pd.concat([read_table(o.path)[0] for o in inputs['summary']], ignore_index=True)
    sites = inputs['sites'][0].facts
    source = params['boundary_source']
    base = params['reference_condition']
    callers = set(sites.get('calling_samples') or [])
    alone = set(sites.get('self_called') or [])
    per_site = values.loc[values.metric == 'site_insulation']
    strength = summary.loc[summary.metric == 'site_insulation'].set_index('sample')
    control = summary.loc[summary.metric == 'site_insulation_over_shifted_control'].set_index('sample')
    rows = {}
    for sample, group in summary.drop_duplicates('sample').set_index('sample').iterrows():
        v = per_site.loc[per_site['sample'] == sample, 'value'].to_numpy(float)
        v = v[np.isfinite(v)]
        flagged = (group.condition == base) if source == 'self_called' else (sample in callers)
        rows[sample] = dict(
            condition=group.condition, sample=sample, boundary_source=source, n_sites=int(strength.n_features.get(sample, 0)),
            n_eligible=len(v), pileup_strength=float(strength.value.get(sample, np.nan)),
            pileup_strength_over_control=float(control.value.get(sample, np.nan)),
            site_variance=float(np.var(v, ddof=1)) if len(v) > 1 else np.nan,
            site_sd=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
            site_median=float(np.median(v)) if len(v) else np.nan,
            calling_samples=';'.join(sorted(callers)) if source == 'held_out' else base, flags=SELF_CALLED if flagged else '')
    reference = [s for s, r in rows.items() if r['condition'] == base]
    clean = [s for s in reference if not rows[s]['flags']] or reference
    ref_var = mean_of([rows[s]['site_variance'] for s in clean])
    ref_strength = mean_of([rows[s]['pileup_strength'] for s in clean])
    for r in rows.values():
        r['reference_site_variance'] = ref_var
        r['variance_ratio_to_reference'] = r['site_variance'] / ref_var if ref_var else np.nan
        r['strength_ratio_to_reference'] = r['pileup_strength'] / ref_strength if ref_strength else np.nan
    table = []
    for cond in dict.fromkeys(r['condition'] for r in rows.values()):
        members = [r for r in rows.values() if r['condition'] == cond]
        table.append(dict(
            condition=cond, sample='', boundary_source=source, n_sites=members[0]['n_sites'],
            n_eligible=int(np.median([m['n_eligible'] for m in members])),
            **{k: mean_of([m[k] for m in members]) for k in ('pileup_strength', 'pileup_strength_over_control', 'site_variance',
                                                              'site_sd', 'site_median', 'reference_site_variance',
                                                              'variance_ratio_to_reference', 'strength_ratio_to_reference')},
            calling_samples=members[0]['calling_samples'],
            flags=';'.join(dict.fromkeys(f for m in members for f in m['flags'].split(';') if f))))
        table += members
    frame = pd.DataFrame(table, columns=COLUMNS)
    ident = identity(params, window_bp=int(params['window']))
    facts = {'reference_condition': base, 'boundary_source': source, 'flank': params['flank'], 'window': params['window'],
             'calling_samples': sorted(callers), 'self_called': sorted(alone), 'n_sites': int(sites.get('n_sites', 0))}
    where = (f"result/boundary_pileup_table/w{params['window']}/{source}/" + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {'summary': write_table(ctx, where + 'summary.parquet', with_identity(frame, ident), facts, tsv=True)}
    return outputs(files, facts={'summary': facts}, stats={'n_samples': len(rows), 'n_sites': facts['n_sites']})

"""Boundary-set verb: the fixed set of positions a pileup is read at, as a site table (peak_set).

Two sources, one table each:
  self_called  the evaluable calls of the boundary set(s) given (the pooled control map's boundaries, the family's own
               fixed set): the control samples that were pooled to call them are measured at them too;
  held_out     the evaluable calls of the samples that call each reference sample's boundaries (held_out_callers,
               the plan's rule: the other samples of the reference condition and, with a registry series fact, the
               samples of other series at the same time); a reference sample with no calling sample contributes its own
               calls and is named in `self_called`.
The table is the union of those positions (sorted, one row per position); the facts name the source and the calling
samples, so the table made from them can say which sample is measured where it took part in calling."""
import pandas as pd

from ._common import COORDS, outputs, read_table, write_table


def run(ctx, inputs, params):
    calls = {}
    for obj in inputs['calls']:
        frame = read_table(obj.path)[0]
        calls[obj.facts.get('sample') or obj.object_id] = frame.loc[frame.evaluable, COORDS]
    source = params['source']
    if source == 'held_out':
        named = {k: list(v or []) for k, v in (params.get('held_out_callers') or {}).items()}
        alone = sorted(r for r in named if not [a for a in named[r] if a in calls and a != r])
        callers = list(dict.fromkeys([a for r in named for a in named[r] if a in calls and a != r] + alone))
        callers = [a for a in callers if a in calls]
    else:
        alone, callers = [], list(calls)
    parts = [calls[a] for a in callers]
    sites = (pd.concat(parts, ignore_index=True).drop_duplicates() if parts else pd.DataFrame(columns=COORDS))
    sites = sites.astype({'chrom': str, 'start': 'int64', 'end': 'int64'}).sort_values(COORDS, kind='stable').reset_index(drop=True)
    facts = {'boundary_source': source, 'calling_samples': callers, 'self_called': alone,
             'reference_condition': params['reference_condition'], 'n_sites': int(len(sites)),
             'n_calls_by_sample': {a: int(len(calls[a])) for a in callers}, 'coordinate_system': '0-based half-open'}
    return outputs({'sites': write_table(ctx, 'sites.parquet', sites, facts)}, facts={'sites': facts},
                   stats={'n_sites': len(sites), 'n_calling_samples': len(callers)})

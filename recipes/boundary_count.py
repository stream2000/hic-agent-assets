"""boundary_count_change: the number of boundaries one sample's insulation track has above one strength cutoff, and
the number its own cutoff calls.

Inputs: track (insulation_track's track table of this sample).
Params: calls (all | evaluable: which of the track's own calls n_boundaries and the domains count); shared_cutoff (a
boundary strength cutoff for every sample, or None).

Outputs: counts.tsv (one row: n_boundaries_shared_cutoff = evaluable local minima whose boundary strength is at or
above shared_cutoff, the cooltools 0.7.0 rule is_boundary = strength >= cutoff with the cutoff given instead of set on
the track; n_minima_evaluable = the evaluable local minima it counts from; n_called_raw = every is_boundary bin (the
track's own cutoff), n_called_evaluable = of them evaluable, n_boundaries = the one `calls` names, boundaries_per_mb
over the evaluable bins' span; n_domains, median_domain_kb, mean_domain_kb = the spans between two consecutive counted
calls on one chromosome, as Crane et al. 2015 take domains between boundaries; the spans before the first and after the
last call are not domains), by_cutoff.tsv (the count at half, the given and double shared_cutoff; no rows without one)
and by_chrom.tsv."""
import numpy as np
import pandas as pd

from _boundary import read_track
from _boundary_calls import check_window
from _hic import Timer, read_job, write_result


def count(t):
    raw = int(t.is_boundary.sum())
    ev = int((t.is_boundary & t.evaluable).sum())
    size = int((t.end - t.start).iloc[0]) if len(t) else 0
    span_mb = int(t.evaluable.sum()) * size / 1e6
    return raw, ev, span_mb


def domains(t, counted):
    """Spans (bp) between consecutive counted calls on each chromosome."""
    called = t[t.is_boundary & (t.evaluable if counted == 'evaluable' else True)]
    return np.concatenate([np.diff(np.sort(g.start.to_numpy())) for _, g in called.groupby('chrom', sort=False)]
                          or [np.array([], dtype=float)])


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    track = read_track(job['inputs']['track'])
    window = int(track.window_bp.iloc[0])
    if len(track):
        check_window(p, window, int((track.end - track.start).iloc[0]), 'boundary_count_change')
    raw, ev, span = count(track)
    head = raw if p['calls'] == 'all' else ev
    cut = p.get('shared_cutoff')
    minima = track.boundary_strength[track.evaluable & np.isfinite(track.boundary_strength)]
    at = {c: int((minima >= c).sum()) for c in ((float(cut) / 2, float(cut), 2 * float(cut)) if cut is not None else ())}
    row = {'window_bp': window, 'n_boundaries_shared_cutoff': at[float(cut)] if cut is not None else float('nan'),
           'n_minima_evaluable': len(minima), 'n_called_raw': raw, 'n_called_evaluable': ev, 'n_boundaries': head,
           'counted': p['calls'], 'evaluable_mb': span, 'boundaries_per_mb': ev / span if span else float('nan')}
    pd.DataFrame([{'shared_cutoff': c, 'n_boundaries_shared_cutoff': n, 'n_minima_evaluable': len(minima),
                   'window_bp': window, 'evaluable_mb': span} for c, n in at.items()],
                 columns=['shared_cutoff', 'n_boundaries_shared_cutoff', 'n_minima_evaluable', 'window_bp',
                          'evaluable_mb']).to_csv(out / 'by_cutoff.tsv', sep='\t', index=False, float_format='%.17g')
    own = (f'the track\'s own cutoff calls {ev} of its {len(minima)} evaluable minima ({window} bp window, {span:.1f} Mb '
           'evaluable): a count that moves with the map\'s depth and noise')
    span = domains(track, p['calls'])
    row.update(n_domains=len(span), median_domain_kb=float(np.median(span)) / 1e3 if len(span) else float('nan'),
               mean_domain_kb=float(span.mean()) / 1e3 if len(span) else float('nan'))
    pd.DataFrame([row]).to_csv(out / 'counts.tsv', sep='\t', index=False, float_format='%.17g')
    rows = []
    for c, g in track.groupby('chrom', sort=False):
        r, e, s = count(g)
        rows.append({'chrom': c, 'window_bp': window, 'n_called_raw': r, 'n_called_evaluable': e, 'evaluable_mb': s})
    pd.DataFrame(rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
    facts = {'window_bp': window, 'counted': p['calls'], 'shared_cutoff': cut, 'seconds': timer.seconds(),
             'on_these_data': own,
             'definition': 'n_boundaries_shared_cutoff: evaluable local minima with strength >= shared_cutoff; '
                           'n_called_raw: bins with is_boundary (the threshold rule of the track); n_called_evaluable: '
                           'of them evaluable; boundaries_per_mb: evaluable calls per Mb of evaluable bins; a domain: the '
                           'span between two consecutive counted calls on one chromosome'}
    write_result(job, tables={'counts': out / 'counts.tsv', 'by_cutoff': out / 'by_cutoff.tsv',
                              'by_chrom': out / 'by_chrom.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

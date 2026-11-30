"""boundary_count_change: the number of boundaries one sample's insulation track calls.

Inputs: track (insulation_track's track table of this sample).
Params: calls (all | evaluable: which count is the headline n_boundaries); shared_cutoff (a boundary strength cutoff
for every sample, or None).

Outputs: counts.tsv (one row: n_called_raw = every is_boundary bin, n_called_evaluable = of them evaluable,
n_boundaries = the headline count, boundaries_per_mb over the evaluable bins' span, n_boundaries_shared_cutoff = evaluable
local minima whose boundary strength is at or above shared_cutoff, the cooltools 0.7.0 rule is_boundary = strength >= cutoff with
the cutoff given instead of set on the track) and by_chrom.tsv."""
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
    shared = (int(((track.boundary_strength >= float(cut)) & track.evaluable).sum()) if cut is not None
              else float('nan'))
    row = {'window_bp': window, 'n_called_raw': raw, 'n_called_evaluable': ev, 'n_boundaries': head,
           'counted': p['calls'], 'evaluable_mb': span, 'boundaries_per_mb': ev / span if span else float('nan'),
           'n_boundaries_shared_cutoff': shared}
    pd.DataFrame([row]).to_csv(out / 'counts.tsv', sep='\t', index=False, float_format='%.17g')
    rows = []
    for c, g in track.groupby('chrom', sort=False):
        r, e, s = count(g)
        rows.append({'chrom': c, 'window_bp': window, 'n_called_raw': r, 'n_called_evaluable': e, 'evaluable_mb': s})
    pd.DataFrame(rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
    facts = {'window_bp': window, 'counted': p['calls'], 'shared_cutoff': cut, 'seconds': timer.seconds(),
             'definition': 'n_called_raw: bins with is_boundary (the threshold rule of the track); n_called_evaluable: '
                           'of them evaluable; boundaries_per_mb: evaluable calls per Mb of evaluable bins'}
    write_result(job, tables={'counts': out / 'counts.tsv', 'by_chrom': out / 'by_chrom.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

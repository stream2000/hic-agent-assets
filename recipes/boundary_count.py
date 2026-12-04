"""boundary_count_change: the number of boundaries one sample's insulation track has above one strength cutoff, and
the number its own cutoff calls.

Inputs: track (insulation_track's track table of this sample).
Params: calls (all | evaluable: which of the track's own calls n_boundaries counts); shared_cutoff (a boundary
strength cutoff for every sample, or None).

Outputs: counts.tsv (one row: n_boundaries_shared_cutoff = evaluable local minima whose boundary strength is at or
above shared_cutoff, the cooltools 0.7.0 rule is_boundary = strength >= cutoff with the cutoff given instead of set on
the track; n_minima_evaluable = the evaluable local minima it counts from; n_called_raw = every is_boundary bin (the
track's own cutoff), n_called_evaluable = of them evaluable, n_boundaries = the one `calls` names; n_domains,
median_domain_kb, mean_domain_kb = the spans between two consecutive boundaries on one chromosome, as Crane et al. 2015
take domains between boundaries, read at the boundaries the count reads (domains_from: the shared cutoff when one is
given and the track can be read at it, else the track's own calls); the spans before the first and after the last are
not domains; with no domain the size is empty with the reason), by_cutoff.tsv (the count, the domains and their size
at half, the given and double shared_cutoff, each at the cutoff the call passed; no rows without one) and by_chrom.tsv. A track called by crane_delta holds strengths on the delta scale and only on the bins it called: it
cannot be read at another cutoff, so the shared-cutoff counts are empty with the reason (the own calls are counted)."""
import numpy as np
import pandas as pd

from _boundary import CRANE, read_track
from _boundary_calls import check_window
from _hic import Timer, read_job, split_parts, write_result

NOT_AT_A_CUTOFF = ('the track was called by crane_delta: its strengths are on the delta scale and only on the bins it '
                   'called, so the minima below its own cutoff are not in it and it cannot be counted at another '
                   'cutoff; tracks made with threshold Li, Otsu or a number can be')


def count(t):
    raw = int(t.is_boundary.sum())
    ev = int((t.is_boundary & t.evaluable).sum())
    size = int((t.end - t.start).iloc[0]) if len(t) else 0
    span_mb = int(t.evaluable.sum()) * size / 1e6
    return raw, ev, span_mb


def spans(at):
    """Spans (bp) between consecutive boundaries (rows of a track) on each chromosome."""
    return np.concatenate([np.diff(np.sort(g.start.to_numpy())) for _, g in at.groupby('chrom', sort=False)]
                          or [np.array([], dtype=float)])


NO_DOMAIN = 'no chromosome has two boundaries at these boundaries, so there is no domain to measure'


def domain_columns(lengths, why=''):
    """n_domains, median_domain_kb, mean_domain_kb and the reason the size is empty, of the spans between boundaries."""
    if why:
        return {'n_domains': float('nan'), 'median_domain_kb': float('nan'), 'mean_domain_kb': float('nan'),
                'median_domain_kb_why_empty': why}
    n = len(lengths)
    return {'n_domains': n, 'median_domain_kb': float(np.median(lengths)) / 1e3 if n else float('nan'),
            'mean_domain_kb': float(lengths.mean()) / 1e3 if n else float('nan'),
            'median_domain_kb_why_empty': '' if n else NO_DOMAIN}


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
    crane = 'threshold_rule' in track and track.threshold_rule.astype(str).eq(CRANE).any()
    why = NOT_AT_A_CUTOFF if crane and cut is not None else ''
    minima = track[track.evaluable & np.isfinite(track.boundary_strength)]
    levels = list(dict.fromkeys((float(cut) / 2, float(cut), 2 * float(cut)))) if cut is not None else []
    at = {c: float('nan') if crane else int((minima.boundary_strength >= c).sum()) for c in levels}
    n_minima = float('nan') if crane else len(minima)
    if cut is not None and not crane:
        bounds, domains_from = minima[minima.boundary_strength >= float(cut)], f'shared_cutoff {g(cut)}'
    else:
        own = track.is_boundary & (track.evaluable if p['calls'] == 'evaluable' else True)
        bounds, domains_from = track[own], f'the track\'s own calls ({p["calls"]})'
    row = {'window_bp': window, 'n_boundaries_shared_cutoff': at[float(cut)] if cut is not None else float('nan'),
           'n_boundaries_shared_cutoff_why_empty': why, 'n_minima_evaluable': n_minima, 'n_called_raw': raw,
           'n_called_evaluable': ev, 'n_boundaries': head, 'counted': p['calls'], 'evaluable_mb': span,
           **domain_columns(spans(bounds)), 'domains_from': domains_from}
    pd.DataFrame([row]).to_csv(out / 'counts.tsv', sep='\t', index=False)
    # each cutoff the call passed (half, given, double): its boundaries and the domains between them, as counts.tsv
    # reads them at the given one
    cols = ['shared_cutoff', 'n_boundaries_shared_cutoff', 'n_boundaries_shared_cutoff_why_empty', 'n_minima_evaluable',
            'n_domains', 'median_domain_kb', 'mean_domain_kb', 'median_domain_kb_why_empty', 'window_bp', 'evaluable_mb']
    pd.DataFrame([{'shared_cutoff': c, 'n_boundaries_shared_cutoff': n, 'n_boundaries_shared_cutoff_why_empty': why,
                   'n_minima_evaluable': n_minima,
                   **domain_columns(spans(minima[minima.boundary_strength >= c]) if not crane else None, why),
                   'window_bp': window, 'evaluable_mb': span} for c, n in at.items()],
                 columns=cols).to_csv(out / 'by_cutoff.tsv', sep='\t', index=False)
    rows = []
    for c, part in track.groupby('chrom', sort=False):
        r, e, s = count(part)
        rows.append({'chrom': c, 'window_bp': window, 'n_called_raw': r, 'n_called_evaluable': e, 'evaluable_mb': s})
    pd.DataFrame(rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False)
    # the same counts per chromosome part (the autosomes and X apart), where the track's chromosomes fall in more than one
    tables = {'counts': out / 'counts.tsv', 'by_cutoff': out / 'by_cutoff.tsv', 'by_chrom': out / 'by_chrom.tsv'}
    parts = split_parts(track.chrom.astype(str))
    if parts:
        part_rows = []
        for name, members in parts.items():
            mine = track[track.chrom.astype(str).isin(members)]
            r, e, s = count(mine)
            low = minima[minima.chrom.astype(str).isin(members)]
            part_rows.append({'part': name, 'chroms': ', '.join(members), 'window_bp': window,
                              'n_boundaries_shared_cutoff': (int((low.boundary_strength >= float(cut)).sum())
                                                             if cut is not None and not crane else float('nan')),
                              'n_minima_evaluable': float('nan') if crane else len(low), 'n_called_raw': r,
                              'n_called_evaluable': e, 'evaluable_mb': s})
        pd.DataFrame(part_rows).to_csv(out / 'parts.tsv', sep='\t', index=False)
        tables['parts'] = out / 'parts.tsv'
    facts = {'window_bp': window, 'counted': p['calls'], 'shared_cutoff': cut, 'seconds': timer.seconds(),
             'threshold_rule': str(track.threshold_rule.iloc[0]) if 'threshold_rule' in track and len(track) else None,
             'definition': 'n_boundaries_shared_cutoff: evaluable local minima with strength >= shared_cutoff; '
                           'n_called_raw: bins with is_boundary (the threshold rule of the track); n_called_evaluable: '
                           'of them evaluable; a domain: the span between two consecutive boundaries on one chromosome, '
                           'at the boundaries domains_from names'}
    write_result(job, tables=tables, facts=facts)


def g(x):
    return f'{float(x):g}'


if __name__ == '__main__':
    main()

"""reference_boundaries: the boundaries of one condition's pooled map, the fixed set the other boundary measures read
every sample at, and the domains between them.

Inputs: maps ([{label, path, group}] the members' cooler URIs at one resolution).
Params: resolution, window, chroms, weight, ignore_diags, threshold, support_fraction, crane_flank_bp,
crane_min_strength, max_iters.

Pooling (as compartment_baseline): raw counts summed (cooler.merge_coolers), balanced again with the first member's
stored balancing parameters; one member: its own map. Then insulation_track's recipe on the pooled map.

Outputs: boundaries.tsv (every call: chrom start end strength evaluable selected_on), domains.tsv (the intervals between
adjacent calls of a chromosome, start to start, the two ends excluded, with the selected_on of both ends), track.tsv
(the pooled map's insulation track). selected_on (_selection): the labels of the pooled member maps, ;-joined: the maps
that chose every call. With members of two or more conditions, facts contact_share_by_condition: each condition's share
of the pooled cis contacts on the chosen chromosomes (the summed raw counts weigh each library by its contacts)."""
import cooler
import cooltools
import pandas as pd

from _boundary import domains_between, insulation_frame
from _boundary_calls import window_on_grid
from _hic import Timer, name_map, pool_maps, read_job, select_chroms, write_result
from _selection import join


def condition_shares(members, chroms):
    """{condition: share of the members' summed cis contacts on `chroms`} when the members hold two or more conditions
    (their group), else None."""
    groups = {str(m.get('group')) for m in members}
    if len(groups) < 2:
        return None
    cis = {}
    for m in members:
        clr = cooler.Cooler(m['path'])
        fetch = clr.matrix(balance=False, as_pixels=True, join=False).fetch
        spelled = name_map(chroms, clr.chromnames)       # a member may spell 'chr1' as '1'
        got = sum(int(fetch(spelled[c])['count'].sum()) for c in chroms if spelled.get(c))
        cis[str(m.get('group'))] = cis.get(str(m.get('group')), 0) + got
    total = sum(cis.values())
    return {g: cis[g] / total for g in sorted(cis)} if total else None


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    members = job['inputs']['maps']
    if not members:
        raise ValueError('reference_boundaries needs the maps to pool (samples=...)')
    uri, pooling, notes = pool_maps(members, out / 'pooled.cool', p['weight'], p['max_iters'],
                                    nproc=int(job.get('nproc', 1)), chroms=p['chroms'])
    weight = 'weight' if pooling['pooled'] else p['weight']
    clr = cooler.Cooler(uri)
    if int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the maps have {clr.binsize} bp bins, not resolution={p["resolution"]}')
    chroms = select_chroms(clr, p['chroms'])
    window = window_on_grid(p['window'], clr.binsize)
    if window != int(p['window']):
        notes.append(f'window {int(p["window"])} bp read as {window} bp, the nearest whole multiple of the {clr.binsize} bp bins '
                     '(half a bin rounded up, as cworld matrix2insulation does)')
    threshold = p['threshold']
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        pass
    track, facts = insulation_frame(clr, window, chroms, weight, int(p['ignore_diags']),
                                    float(p['support_fraction']), threshold, nproc=int(job.get('nproc', 1)),
                                    crane_flank_bp=int(p['crane_flank_bp']),
                                    crane_min_strength=float(p['crane_min_strength']))
    track.to_csv(out / 'track.tsv', sep='\t', index=False, float_format='%.17g')
    called = track.loc[track.is_boundary, ['chrom', 'start', 'end', 'boundary_strength', 'evaluable']].rename(
        columns={'boundary_strength': 'strength'})
    called['selected_on'] = join(*(m['label'] for m in members))
    called['window_bp'] = window
    called.to_csv(out / 'boundaries.tsv', sep='\t', index=False, float_format='%.17g')
    domains = domains_between(called)
    domains.to_csv(out / 'domains.tsv', sep='\t', index=False)
    shares = condition_shares(members, chroms)
    if shares:
        facts['contact_share_by_condition'] = shares
        notes.append('pooled over the maps of ' + ', '.join(f'{c} ({v:.1%} of the cis contacts)' for c, v in shares.items())
                     + ': the summed raw counts weigh each library by its contacts, so a reading on these boundaries '
                     'and domains leans toward the boundaries and domains of the condition with the larger share')
    facts.update({'pooling': pooling, 'members': [m['label'] for m in members],
                  'conditions': sorted({str(m.get('group')) for m in members}), 'bin_size': int(clr.binsize),
                  'window_bp': window, 'chroms': chroms, 'n_called': int(len(called)),
                  'n_evaluable': int(called.evaluable.sum()), 'n_domains': int(len(domains)), 'seconds': timer.seconds(),
                  'tool': f'cooler merge + balance, cooltools {cooltools.__version__} insulation'})
    files = {'pooled_map': out / 'pooled.cool'} if pooling['pooled'] else {}
    write_result(job, tables={'boundaries': out / 'boundaries.tsv', 'domains': out / 'domains.tsv',
                              'track': out / 'track.tsv'}, files=files, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

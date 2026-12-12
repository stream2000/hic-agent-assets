"""reference_boundaries: the boundaries of one condition's pooled map, the fixed set the other boundary measures read
every sample at, and the domains between them.

Inputs: maps ([{label, path, group}] the members' cooler URIs at one resolution), or in lookup mode a finished
reference_boundaries result (domains and its companion tables).
Params: resolution, window, chroms, weight, ignore_diags, threshold, support_fraction, crane_flank_bp,
crane_min_strength, max_iters, locus (optional position or interval).

Pooling (as compartment_baseline): raw counts summed (cooler.merge_coolers), balanced again with the first member's
stored balancing parameters; one member: its own map. Then insulation_track's recipe on the pooled map.

Outputs: boundaries.tsv (every call: chrom start end strength evaluable selected_on), domains.tsv (the intervals between
adjacent calls of a chromosome, start to start, the two ends excluded, with the selected_on of both ends), track.tsv
(the pooled map's insulation track), summary.tsv (one row: n_called, n_evaluable, n_domains, n_members and, with
members of two or more conditions, the largest and smallest condition's share of the pooled contacts and every
condition's share as text; facts on_these_data says which condition the set leans toward). selected_on (_selection): the labels of the pooled member maps, ;-joined: the maps
that chose every call. With members of two or more conditions, facts contact_share_by_condition: each condition's share
of the pooled cis contacts on the chosen chromosomes (the summed raw counts weigh each library by its contacts)."""
import cooler
import cooltools
import pandas as pd

from _boundary import chrom_sizes, domains_between, insulation_frame
from _boundary_calls import window_on_grid
from _hic import Timer, name_map, part_counts, pool_maps, read_job, select_chroms, split_parts, write_result
from _maps import region, sizes_of
from _selection import join


def locus_interval(text, sizes, chroms):
    """A position is a one-base interval. A chromosome outside the call was never searched."""
    name, _, span = str(text).partition(':')
    if not span:
        raise ValueError('locus needs chrom:position or chrom:start-end in 0-based bp')
    if '-' not in span:
        text = f"{name}:{span}-{int(span.replace(',', '')) + 1}"
    chrom, start, end = region(text, sizes)
    if chrom not in chroms:
        raise ValueError(f'locus {text} is outside chroms, include {chrom} in chroms')
    return chrom, start, end


def containing_domains(domains, locus):
    chrom, start, end = locus
    return domains.loc[(domains.chrom == chrom) & (domains.start <= start) & (domains.end >= end)]


def write_lookup(text, locus, domains, out, tables, facts):
    hits = containing_domains(domains, locus)
    tables['containing'] = out / 'containing.tsv'
    hits.to_csv(tables['containing'], sep='\t', index=False)
    facts['n_containing'] = len(hits)
    found = ', '.join(f'{r.chrom}:{r.start}-{r.end}' for r in hits.itertuples())
    message = (f'{text} lies entirely within {found}.' if found else
               f'No reference domain contains {text} in full (0 matches).')
    previous = facts.get('on_these_data')
    facts['on_these_data'] = [previous, message] if previous else message


def lookup_reference(job, out):
    """Use the original track's scope, including searched chromosomes on which no domain was called."""
    inputs = job['inputs']
    if not all(k in inputs for k in ('reference', 'ref_track', 'ref_boundaries', 'ref_summary')):
        raise ValueError('give reference= the completed reference_boundaries result with its track and summary')
    shared = {name: inputs['ref_' + name] for name in ('track', 'boundaries', 'summary', 'parts')
              if 'ref_' + name in inputs}
    shared['domains'] = inputs['reference']
    track = pd.read_csv(shared['track'], sep='\t', dtype={'chrom': str}, usecols=['chrom', 'end'], keep_default_na=False)
    sizes = chrom_sizes({'reference': track})
    text = job['params']['locus']
    if not name_map([str(text).partition(':')[0]], sizes):
        raise ValueError(f'locus {text} is outside the chromosomes searched in the reference')
    locus = locus_interval(text, sizes, sizes)
    domains = pd.read_csv(shared['domains'], sep='\t', dtype={'chrom': str}, keep_default_na=False)
    summary = pd.read_csv(shared['summary'], sep='\t').iloc[0]
    facts = {k: int(summary[k]) for k in ('n_called', 'n_evaluable', 'n_domains')}
    facts['chroms'] = list(track.chrom.unique())
    if 'contact_shares' in summary:
        facts['on_these_data'] = 'The pooled cis contact shares were ' + summary.contact_shares
    # Figures use the first table's folder. Only the original call owns the boundary profile.
    tables = {}
    write_lookup(text, locus, domains, out, tables, facts)
    write_result(job, tables={**tables, **shared}, facts=facts)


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
    if p.get('mode') == 'lookup':
        return lookup_reference(job, out)
    timer = Timer()
    members = job['inputs']['maps']
    if not members:
        raise ValueError('reference_boundaries needs the maps to pool (samples=...)')
    uri, pooling, notes = pool_maps(members, out / 'pooled.cool', p['weight'], p['max_iters'],
                                    nproc=int(job.get('nproc', 1)), chroms=p['chroms'])
    weight = 'weight' if pooling['pooled'] else p['weight']
    # the run's timings under one seconds key (left out where results are compared)
    pooling['seconds'] = {k[:-len('_seconds')]: pooling.pop(k) for k in [k for k in pooling if k.endswith('_seconds')]}
    clr = cooler.Cooler(uri)
    if int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the maps have {clr.binsize} bp bins, not resolution={p["resolution"]}')
    chroms = select_chroms(clr, p['chroms'])
    locus = locus_interval(p['locus'], sizes_of(clr), chroms) if p.get('locus') is not None else None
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
    summary = {'n_called': int(len(called)), 'n_evaluable': int(called.evaluable.sum()), 'n_domains': int(len(domains)),
               'n_members': len(members)}
    shares = condition_shares(members, chroms)
    if shares:
        # a property of this set: the pooling weighs each library by its contacts; printed under the main reading
        facts['contact_share_by_condition'] = shares
        summary.update({'contact_share_largest': max(shares.values()), 'contact_share_smallest': min(shares.values()),
                        'contact_shares': '; '.join(f'{c} {v:.1%}' for c, v in shares.items())})
        said = ('pooled over ' + ', '.join(f'{c} ({v:.1%} of the cis contacts)' for c, v in shares.items()))
        top = max(shares, key=shares.get)
        leans = top if round(shares[top], 3) > round(min(shares.values()), 3) else ''
        facts['contact_share_leans_toward'] = leans
        if leans:
            said += (f': the summed raw counts weigh each library by its contacts, so a reading on these boundaries '
                     f'and domains leans toward the boundaries and domains of {top}, the condition with the larger share')
        facts['on_these_data'] = said
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    facts.update({'pooling': pooling, 'members': [m['label'] for m in members],
                  'conditions': sorted({str(m.get('group')) for m in members}), 'bin_size': int(clr.binsize),
                  'window_bp': window, 'chroms': chroms, 'n_called': int(len(called)),
                  'n_evaluable': int(called.evaluable.sum()), 'n_domains': int(len(domains)), 'seconds': timer.seconds(),
                  'tool': f'cooler merge + balance, cooltools {cooltools.__version__} insulation'})
    files = {'pooled_map': out / 'pooled.cool'} if pooling['pooled'] else {}
    tables = {'summary': out / 'summary.tsv', 'boundaries': out / 'boundaries.tsv', 'domains': out / 'domains.tsv',
              'track': out / 'track.tsv'}
    if locus:
        write_lookup(p['locus'], locus, domains, out, tables, facts)
    parts = part_counts(split_parts(chroms, map_names=clr.chromnames), n_called=called.chrom,
                        n_evaluable=called.chrom[called.evaluable.astype(bool)], n_domains=domains.chrom)
    if parts is not None:       # the counts per chromosome part (the autosomes and X apart)
        parts.to_csv(out / 'parts.tsv', sep='\t', index=False)
        tables['parts'] = out / 'parts.tsv'
    write_result(job, tables=tables, files=files, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

"""domain_rescaled_pileup: the average of a set of domains each rescaled with its flanks to one square, observed over
expected, one map (coolpup.py 1.1.0 --local --rescale, Flyamer et al. 2020).

Inputs: map (cooler URI at `resolution`); domains: an interval table (nested domains allowed) or a boundary table (see
_domains.py). Params: resolution, chroms, view (arms | chrom), weight, ignore_diags, pileup_expected (cis_expected |
shifted_controls), rescale_size, rescale_flank, nshifts, seed.

Steps:
1. the domains on the selected chromosomes, each within one view region (_domains.prepare), exact duplicates read
   once;
2. pileup_expected cis_expected: cooltools expected_cis over the view (ignore_diags, smooth off; the CLI expected-cis
   the reference ran), then coolpuppy.coolpup.pileup(local=True, rescale=True, expected_df=..., min_diag=ignore_diags,
   nproc=1) - each window divided by its own expected before rescaling (coolpup.py's default ooe);
   shifted_controls: the same pileup without an expected, nshifts randomly shifted control windows per domain between
   100 kb and 1 Mb (coolpup.py defaults), seed, nproc=1 (with nproc > 1 the pool workers share the seeded generator and
   the pileup changes from run to run);
3. coolpuppy writes 0 in the masked near-diagonal band; those pixels become NaN (the reference ref_dump.py did so);
4. readouts (_domains.rescaled_readouts): domain_oe = mean of the domain block, flank_oe = mean of the two blocks
   between the domain and its flanks in the upper triangle.

Outputs: summary.tsv (one row: domain_oe, flank_oe, domain_over_flank, n_domains, n_windows, and how many of the domains were selected on
this map: _domains.selection), pileup.tsv (row col value, the matrix), parts.tsv where the domains' chromosomes fall in
more than one part (_hic.split_parts: the autosomes, X, each phased copy): the same pile-up of each part's domains,
from the same pass (coolpuppy groupby: the whole pile-up is its 'all' row, the windows' sums over every part)."""
import cooltools
import numpy as np
import pandas as pd
from coolpuppy import coolpup

from _domains import COORDS, chroms_left_out, prepare, rescaled_readouts, selection
from _selection import join
from _hic import Timer, part_of, read_job, split_parts, write_result

MINSHIFT, MAXSHIFT = 100000, 1000000          # coolpup.py 1.1.0 --minshift / --maxshift defaults (the reference's values)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr, chroms, dom, view, facts, notes = prepare(job)
    ig, size, flank = int(p['ignore_diags']), int(p['rescale_size']), float(p['rescale_flank'])
    features = dom[COORDS].drop_duplicates().sort_values(COORDS, kind='stable').reset_index(drop=True)
    if not len(features):
        raise ValueError('no domain lies inside a view region of the selected chromosomes')
    common = dict(features_format='bed', view_df=view, clr_weight_name=p['weight'], local=True, rescale=True,
                  rescale_size=size, rescale_flank=flank, min_diag=ig, nproc=1)
    # the chromosome parts (the autosomes and X apart), where the domains fall in more than one: one pass with
    # coolpuppy's groupby gives each part's pile-up and the whole one (its 'all' row), each window read once
    parts = split_parts(chroms, map_names=clr.chromnames)
    if parts:
        features['part'] = part_of(features.chrom, parts)
        common['groupby'] = ['part1']                  # local pile-ups pair each window with itself: part1, part2
    if p['pileup_expected'] == 'cis_expected':
        expected = cooltools.expected_cis(clr, view_df=view, ignore_diags=ig, smooth=False, aggregate_smoothed=False,
                                          clr_weight_name=p['weight'], nproc=int(job.get('nproc', 1)))
        piled = coolpup.pileup(clr, features, expected_df=expected, **common)
        control = 'the cooltools cis expected of the view region (balanced.avg, smooth off)'
    else:
        piled = coolpup.pileup(clr, features, nshifts=int(p['nshifts']), minshift=MINSHIFT, maxshift=MAXSHIFT,
                               seed=int(p['seed']), **common)
        control = (f'{int(p["nshifts"])} randomly shifted control windows per domain ({MINSHIFT}-{MAXSHIFT} bp, '
                   f'seed {int(p["seed"])})')
    by_part = {str(r['part1']): r for _, r in piled.iterrows()} if parts else {}
    row = by_part['all'] if parts else piled.iloc[0]
    n_windows = int(row['n'])
    if n_windows == 0:
        raise ValueError(f'coolpuppy piled none of the {len(features)} domains (each window with its flanks must lie '
                         f'inside one view region)')
    matrix = np.asarray(row['data'], dtype=float)
    matrix[matrix == 0] = np.nan
    ro = rescaled_readouts(matrix, flank)
    long = pd.DataFrame(matrix).stack(dropna=False).rename('value').reset_index()
    long.columns = ['row', 'col', 'value']
    long.to_csv(out / 'pileup.tsv', sep='\t', index=False, float_format='%.17g')
    marks = dom.groupby(COORDS, sort=False).selected_on.agg(lambda x: join(*x)).reset_index()
    chosen, sel_facts = selection(marks, job.get('label') or 'map')
    facts.update(sel_facts)
    summary = {'domain_oe': ro['domain_oe'], 'flank_oe': ro['flank_oe'],
               'domain_over_flank': ro['domain_over_flank'], 'n_domains': int(len(features)),
               'n_windows': n_windows, **chosen, 'chroms_left_out': chroms_left_out(facts)}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    tables = {'summary': out / 'summary.tsv', 'pileup': out / 'pileup.tsv'}
    part_rows = []
    for name, members in parts.items():
        mine = features[features.part == name]
        got = by_part.get(name)
        if got is None or int(got['n']) == 0:
            part_rows.append({'part': name, 'chroms': ', '.join(members), 'n_domains': len(mine), 'n_windows': 0})
            continue
        m = np.asarray(got['data'], dtype=float)
        m[m == 0] = np.nan
        r = rescaled_readouts(m, flank)
        part_rows.append({'part': name, 'chroms': ', '.join(members), 'domain_oe': r['domain_oe'],
                          'flank_oe': r['flank_oe'], 'n_domains': len(mine), 'n_windows': int(got['n'])})
    if part_rows:
        pd.DataFrame(part_rows, columns=['part', 'chroms', 'domain_oe', 'flank_oe', 'n_domains', 'n_windows']).to_csv(
            out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    if n_windows < len(features):
        notes.append(f'coolpuppy piled {n_windows} of {len(features)} domains (a window with its flanks must lie inside '
                     'one view region and the chromosome)')
    if len(features) < len(dom):
        notes.append(f'{len(dom) - len(features)} exact duplicate domains read once')
    facts.update({'ignore_diags': ig, 'seconds': timer.seconds(), 'domain_block': ro['block'],
                  'pileup_expected': p['pileup_expected'], 'control': control,
                  'tool': f'coolpuppy 1.1.0 coolpup.pileup(local=True, rescale=True, rescale_size={size}, '
                          f'rescale_flank={flank}, min_diag={ig}, nproc=1); cooltools {cooltools.__version__}',
                  'masked_band': 'pixels coolpuppy writes as 0 (the near-diagonal band) are NaN'})
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

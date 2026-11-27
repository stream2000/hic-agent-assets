"""loop_anchor_pair_contacts: centre O/E from each primary loop's 5' anchor to the other 3' loop anchors (extended loops).

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); loops: the primary loop set (BEDPE).
Params: chroms, weight, min_distance, max_distance, direction, exclude_partner (locked true), flank, center_window,
shift_controls, min_shift, max_shift, shift_seed, scaled_total.

Steps (old site_pairs loop_anchors mode + measure_features loop mode, unchanged numerics; see _loops.py):
1. the primary loops (cis, on the analysed chromosomes, spelled as the maps spell them) give every link primary 5'
   anchor -> another 3' anchor of the set beyond the partner (or beyond the 5' anchor), the target midpoint
   min_distance..max_distance from the 5' anchor's, pairs already in the primary set left out (van Ruiten et al. 2022);
2. each distinct coordinate pair is piled up once on every map (O/E against the map's own unsmoothed per-chromosome
   cis expected, +-flank), with the same distance filter;
3. a pair counts where its centre is finite in every map (equal weight per pair); scaled contacts: the balanced
   observed at the same centre pixels times scaled_total over the map's balanced cis total (GENOVA's equal-total
   scaling, as the paper's maps scaled to 100 million contacts).

Outputs: summary.tsv (per map), values.tsv (per link with its lineage, per map), pairs.tsv (the links and lineage),
pileup.tsv (the aggregate O/E window per map)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _loops import (BEDPE, LINEAGE, check_window, chroms_of, distance_filter, feature_ids, joint_pileup,
                    loop_anchor_pairs, read_bedpe, same_bins, spelled)


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    maps = job['inputs']['maps']
    size = same_bins(maps)
    clr = cooler.Cooler(maps[0]['path'])
    chroms = chroms_of(clr, p['chroms'])
    check_window(int(p['flank']), size, int(p['center_window']))
    if p['direction'] not in ('beyond_partner', 'downstream'):
        raise ValueError(f"direction is beyond_partner or downstream, got {p['direction']!r}")
    if not p.get('exclude_partner', True):
        raise ValueError('exclude_partner is locked true: an extended loop is by definition not a primary loop '
                         '(van Ruiten et al. 2022 Methods)')
    given = read_bedpe(job['inputs']['loops'])
    primary, n_unknown, mapping = spelled(given, clr)
    cis = primary.chrom1.eq(primary.chrom2) & primary.chrom1.isin(chroms)
    primary = primary.loc[cis].reset_index(drop=True)
    min_d, max_d = int(p['min_distance']), int(p['max_distance'])
    links = loop_anchor_pairs(primary, min_d, max_d, p['direction'])
    if not len(links):
        raise ValueError(f'no extended loop pair: {len(primary)} primary loops on {chroms} give no other 3\' anchor '
                         f'{min_d:,}-{max_d:,} bp from a 5\' anchor')
    links['feature_id'] = feature_ids(links)
    unique = links.drop_duplicates('feature_id')[BEDPE].reset_index(drop=True)
    kept, filt = distance_filter(unique, size, chroms, min_d, max_d)
    kept['feature_id'] = feature_ids(kept)
    scaled = p.get('scaled_total')
    q = dict(chroms=chroms, weight=p['weight'], flank=int(p['flank']), center_window=int(p['center_window']),
             min_diag=None, expected_value_col='balanced.avg', shift_controls=int(p['shift_controls']),
             min_shift=int(p['min_shift']), max_shift=int(p['max_shift']), shift_seed=int(p['shift_seed']),
             donut=False, p2ll=False, scaled_total=float(scaled) if scaled else None)
    rows, values, cells, facts = joint_pileup(maps, kept, q, nproc=int(job.get('nproc', 1)))
    summary = pd.DataFrame(rows).rename(columns={'n_loops': 'n_pairs'})
    summary.insert(3, 'n_links', int(len(links)))
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    per_pair = values.drop(columns=BEDPE)
    linked = links[['feature_id'] + BEDPE + LINEAGE].merge(per_pair, on='feature_id', how='inner')
    linked.to_csv(out / 'values.tsv', sep='\t', index=False)
    links[['feature_id'] + BEDPE + LINEAGE].to_csv(out / 'pairs.tsv', sep='\t', index=False)
    cells.to_csv(out / 'pileup.tsv', sep='\t', index=False)
    facts.update({f'pileup_{k}': v for k, v in filt.items()})
    facts.update({'chroms': chroms, 'n_primary_loops': int(len(primary)),
                  'n_primary_not_cis_or_not_analysed': int((~cis).sum()), 'n_rows_on_unknown_chromosome': n_unknown,
                  'n_links': int(len(links)), 'n_distinct_pairs': int(len(unique)),
                  'pairing': {'min_distance': min_d, 'max_distance': max_d, 'direction': p['direction'],
                              'exclude_partner': True},
                  'scaled_total': scaled, 'chromosome_names': {k: v for k, v in mapping.items() if k != v} or 'as given',
                  'seconds': timer.seconds()})
    notes = [f'{len(links)} links from {len(primary)} primary loops give {len(unique)} distinct coordinate pairs; '
             'each pair counts once in a map\'s mean, a pair shared by several primary loops appears once per link in '
             'values.tsv']
    write_result(job, tables={'summary': out / 'summary.tsv', 'values': out / 'values.tsv', 'pairs': out / 'pairs.tsv',
                              'pileup': out / 'pileup.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

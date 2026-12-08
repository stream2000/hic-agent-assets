"""loop_anchor_pair_contacts: centre O/E from each primary loop's 5' anchor to the other 3' loop anchors (extended loops).

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); loops: the primary loop set (BEDPE).
Params: chroms, weight, min_distance, max_distance, direction, exclude_partner (locked true), flank, center_window,
scaled_total, distance_classes, selected_on.

Steps:
1. the primary loops (cis, on the analysed chromosomes, spelled as the maps spell them) give every link primary 5'
   anchor -> another 3' anchor of the set beyond the partner (or beyond the 5' anchor), the target midpoint
   min_distance..max_distance from the 5' anchor's, pairs already in the primary set left out (van Ruiten et al. 2022);
2. each distinct coordinate pair is piled up once on every map (O/E against the map's own unsmoothed per-chromosome
   cis expected, +-flank), with the same distance filter;
3. a pair counts where its centre is finite in every map (equal weight per pair); scaled contacts: the balanced
   observed at the same centre pixels times scaled_total over the map's balanced cis total beyond the diagonal mask (GENOVA's equal-total
   scaling, as the paper's maps scaled to 100 million contacts);
4. the same two readings within distance classes: the eligible pairs cut into distance_classes equal-count classes at
   the quantiles of their midpoint separation (as loop_retention's length classes), each class summed the same way;
5. selected_on: a pair was selected where the loops giving its anchors were, its primary loop and every loop whose 3'
   anchor is its target (selected_on=, else the loops table's selected_on column, unknown without one), set against
   the maps read as loop_strength does (_selection).

Outputs: summary.tsv (per map; the nearest and farthest class beside the whole range), values.tsv (per link with its
lineage, per map), pairs.tsv (the links and lineage), pileup.tsv (the aggregate O/E window per map), by_distance.tsv
(per map and distance class)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _loops import (BEDPE, LINEAGE, chroms_of, flank_of, distance_filter, feature_ids, joint_pileup,
                    loop_anchor_pairs, read_bedpe, same_bins, spelled)
from _selection import attach, join, selected_on_of


def by_distance(values, summary, k, center_window, scaled_total):
    """Per map and distance class: center_oe (summed observed / summed expected) and scaled_contacts (mean balanced
    observed per centre pixel x scaled_total / the map's balanced cis total) over the eligible pairs of the class, and
    expected_scaled (the mean expected at the same pixels, scaled the same way: on one map scaled_contacts = center_oe
    x expected_scaled).
    Classes: equal-count at the quantiles of the eligible pairs' midpoint separation, left-closed, the outer classes
    open (loop_retention.classes_of)."""
    v = values.loc[np.isfinite(values.center_oe)].copy()
    v['distance_bp'] = ((v.start2 + v.end2 - v.start1 - v.end1) / 2).abs()
    pairs = v.drop_duplicates('feature_id')
    edges = np.quantile(pairs.distance_bp, np.linspace(0, 1, k + 1)) if len(pairs) else np.full(k + 1, np.nan)
    v['distance_class'] = np.clip(np.searchsorted(edges[1:-1], v.distance_bp, side='right'), 0, k - 1) + 1
    total = summary.set_index('sample')['balanced_cis_total'] if 'balanced_cis_total' in summary else None
    rows = []
    for (sample, condition), g in v.groupby(['sample', 'condition'], sort=False, dropna=False):
        for c in range(1, k + 1):
            x = g.loc[g.distance_class.eq(c)]
            e = float(x.center_exp.sum())
            row = dict(sample=sample, condition=condition, distance_class=c, low_bp=float(edges[c - 1]),
                       high_bp=float(edges[c]), n_pairs=int(len(x)),
                       center_oe=float(x.center_obs.sum() / e) if len(x) and e > 0 else np.nan)
            if scaled_total and total is not None:
                whole = float(total.get(sample, np.nan))
                n, ok = len(x) * center_window ** 2, len(x) and whole > 0
                row['scaled_contacts'] = float(x.center_obs.sum() / n * scaled_total / whole) if ok else np.nan
                row['expected_scaled'] = float(x.center_exp.sum() / n * scaled_total / whole) if ok else np.nan
            rows.append(row)
    return pd.DataFrame(rows), edges


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    maps = job['inputs']['maps']
    size = same_bins(maps)
    clr = cooler.Cooler(maps[0]['path'])
    chroms = chroms_of(clr, p['chroms'])
    choice = {}
    flank = flank_of(p['flank'], size, int(p['center_window']), choice)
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
    q = dict(chroms=chroms, weight=p['weight'], flank=flank, center_window=int(p['center_window']),
             min_diag=None, expected_value_col='balanced.avg', p2ll=False,
             scaled_total=float(scaled) if scaled else None)
    rows, values, cells, facts = joint_pileup(maps, kept, q, nproc=int(job.get('nproc', 1)))
    # a pair was selected where the loops giving its two anchors were: its primary loop (the 5' anchor) and every
    # loop whose 3' anchor is its target
    marks, how = selected_on_of([job['inputs']['loops']], primary, BEDPE, p.get('selected_on'), mapping)
    by_loop, by_target = {}, {}       # by chromosome and the anchors in midpoint order, as the links name them
    for (chrom, s1, e1, _, s2, e2), mark in zip(primary[BEDPE].itertuples(index=False, name=None), marks):
        left, right = sorted(((s1, e1), (s2, e2)), key=lambda anchor: (sum(anchor), anchor))
        by_loop[chrom, left, right] = join(by_loop.get((chrom, left, right)), mark)
        by_target[chrom, right] = join(by_target.get((chrom, right)), mark)
    of_pair = {}
    for pair, chrom, s1, e1, s2, e2, t1, t2 in links[['feature_id', 'chrom1', 'start1', 'end1', 'primary_start2',
                                                      'primary_end2', 'start2', 'end2']].itertuples(index=False, name=None):
        of_pair[pair] = join(of_pair.get(pair), by_loop[chrom, (s1, e1), (s2, e2)], by_target[chrom, (t1, t2)])
    eligible = set(values.loc[values.center_oe.notna(), 'feature_id'])
    notes = []
    attach(rows, {f: of_pair[f] for f in kept.feature_id if f in eligible}, [m['label'] for m in maps], facts, notes,
           unit='pairs', how=how)
    if 'lowest_anchor_coverage' in facts:            # a fact of the call (CARD.md), no threshold
        notes.append(facts['lowest_anchor_coverage']['line'])
    summary = pd.DataFrame(rows).rename(columns={'n_loops': 'n_pairs'})
    summary.insert(3, 'n_links', int(len(links)))
    k = int(p.get('distance_classes') or 0)
    if k >= 2:
        classes, edges = by_distance(values, summary, k, int(p['center_window']), float(scaled) if scaled else None)
        for name, c in (('nearest', 1), ('farthest', k)):
            part = classes.loc[classes.distance_class.eq(c)].set_index('sample')
            for col in ('center_oe', 'scaled_contacts'):
                if col in part:
                    summary[f'{col}_{name}'] = summary['sample'].map(part[col])
        classes.to_csv(out / 'by_distance.tsv', sep='\t', index=False)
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
             'values.tsv'] + notes
    tables = {'summary': out / 'summary.tsv', 'values': out / 'values.tsv', 'pairs': out / 'pairs.tsv',
              'pileup': out / 'pileup.tsv'}
    if k >= 2:
        tables['by_distance'] = out / 'by_distance.tsv'
        facts['distance_classes'] = {'k': k, 'edges_bp': [float(x) for x in edges],
                                     'rule': 'equal-count classes at the quantiles of the eligible pairs\' midpoint '
                                             'separation, left-closed'}
    if choice:
        facts.setdefault('choices', {}).update(choice['choices'])
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

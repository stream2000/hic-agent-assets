"""Pairs of 1D sites as a loop set: every two sites of one set on the same chromosome whose midpoints lie within
[min_distance, max_distance] (bp, closed), the left site as anchor 1. This is the pair generation of coolpup.py
pairwise mode (Flyamer 2020: "all pairwise combinations of regions in a BED file" within --mindist/--maxdist, cis
only), written out so the existing measure_loops (cooltools pileup, coolpup.py shifted controls) can pile them up.

Chromosome names are respelled as the matrix spells them (chr19 / 19); sites off the analysed chromosomes are left
out. Identical intervals are counted once; two different sites in one bin both stay (coolpup.py keeps them).

With a second site set (partner_sites) the pairs are every combination of one site of the first set and one of the
second on the same chromosome, within the same midpoint distance range. coolpup.py 1.1.0 has no second-bed option:
its explicit pairs are a bedpe (kind "bedpe": rows with both ends, filtered on |centre2 - centre1| between mindist and
maxdist), so the A x B pairs are that bedpe written out. The upstream site is anchor 1 of each row, as in the one-set
case (measure_loops reads the upper triangle); the 3x3 centre of a snippet is the same either way, only the cells map of
a pair with its A site downstream is transposed. A pair that two sites in both sets form twice is kept once, and a
site in both sets is never paired with itself.

With primary loops, each upstream anchor is paired with other downstream loop anchors on the same chromosome.
The measured BEDPE contains each pair once. The parquet keeps every link from a primary loop to a measured pair.
"""
from bisect import bisect_left, bisect_right
import cooler
import numpy as np
import pandas as pd

from ._common import COORDS, one, outputs, read_table, reference_spelling, write_table
from .measure_features import LOOP_PAIR_LINEAGE, feature_ids
from .overview_science import BEDPE


def pairs_of(sites, min_distance, max_distance):
    """All cis pairs of sites (sorted by midpoint) whose midpoint distance is in [min_distance, max_distance]."""
    out = []
    for chrom, group in sites.groupby('chrom', sort=False):
        group = group.assign(mid=(group.start + group.end) // 2).sort_values(['mid', 'start', 'end'])
        mids, starts, ends = group.mid.to_numpy(), group.start.to_numpy(), group.end.to_numpy()
        i, j = np.triu_indices(len(group), k=1)
        d = mids[j] - mids[i]
        keep = (d >= min_distance) & (d <= max_distance)
        i, j = i[keep], j[keep]
        out.append(pd.DataFrame({'chrom1': chrom, 'start1': starts[i], 'end1': ends[i],
                                 'chrom2': chrom, 'start2': starts[j], 'end2': ends[j]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=BEDPE)


def cross_pairs_of(sites, partners, min_distance, max_distance):
    """All cis pairs of one site of sites and one of partners whose midpoint distance is in [min_distance,
    max_distance]: the upstream site (smaller midpoint; the site of `sites` on a tie) is anchor 1, each pair once."""
    out = []
    for chrom, a in sites.groupby('chrom', sort=False):
        b = partners.loc[partners.chrom == chrom]
        if not len(b):
            continue
        a_mid, b_mid = ((a.start + a.end) // 2).to_numpy(), ((b.start + b.end) // 2).to_numpy()
        i, j = np.meshgrid(np.arange(len(a)), np.arange(len(b)), indexing='ij')
        i, j = i.ravel(), j.ravel()
        d = np.abs(b_mid[j] - a_mid[i])
        # a site in both sets is not a pair with itself (min_distance 0 let it through as an on-diagonal snippet; G6 F6)
        same = (a.start.to_numpy()[i] == b.start.to_numpy()[j]) & (a.end.to_numpy()[i] == b.end.to_numpy()[j])
        keep = (d >= min_distance) & (d <= max_distance) & ~same
        i, j = i[keep], j[keep]
        a_first = a_mid[i] <= b_mid[j]
        s1, e1 = np.where(a_first, a.start.to_numpy()[i], b.start.to_numpy()[j]), np.where(a_first, a.end.to_numpy()[i], b.end.to_numpy()[j])
        s2, e2 = np.where(a_first, b.start.to_numpy()[j], a.start.to_numpy()[i]), np.where(a_first, b.end.to_numpy()[j], a.end.to_numpy()[i])
        out.append(pd.DataFrame({'chrom1': chrom, 'start1': s1, 'end1': e1, 'chrom2': chrom, 'start2': s2, 'end2': e2}))
    frame = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=BEDPE)
    return frame.drop_duplicates().sort_values(['chrom1', 'start1', 'end1', 'start2', 'end2']).reset_index(drop=True)


def loop_anchor_pairs(loops, min_distance, max_distance, direction):
    """Find distal targets in midpoint order and keep their links to primary loops."""
    pairs = []
    for chrom, group in loops.groupby('chrom1', sort=False):
        # Use twice the midpoint so half-base distances are exact.
        called = set()
        for start1, end1, start2, end2 in group[['start1', 'end1', 'start2', 'end2']].itertuples(index=False, name=None):
            left, right = sorted(((start1, end1), (start2, end2)), key=lambda anchor: (sum(anchor), anchor))
            called.add((left, right))
        targets = sorted({right for _, right in called}, key=lambda anchor: (sum(anchor), anchor))
        mids = [sum(anchor) for anchor in targets]
        primaries = sorted(called)
        primary_ids = feature_ids(pd.DataFrame(
            [(chrom, *left, chrom, *right) for left, right in primaries], columns=BEDPE))
        for (left, partner), primary_id in zip(primaries, primary_ids):
            midpoint = sum(left)
            downstream_of = sum(partner) if direction == 'beyond_partner' else midpoint
            first = max(bisect_right(mids, downstream_of), bisect_left(mids, midpoint + 2 * min_distance))
            last = bisect_right(mids, midpoint + 2 * max_distance)
            hits = (target for target in targets[first:last] if (left, target) not in called)
            for rank, target in enumerate(hits, 1):
                distance = (sum(target) - midpoint) / 2
                pairs.append((chrom, *left, chrom, *target, primary_id, *partner, distance, rank))
    return pd.DataFrame(pairs, columns=BEDPE + LOOP_PAIR_LINEAGE)


def read_sites(ctx, obj, matrix, data, chroms, what):
    """A site set as the matrix spells its chromosomes, on the analysed chromosomes, identical intervals once."""
    sites = read_table(obj.path)[0][COORDS].copy()
    sites['chrom'] = sites.chrom.astype(str)
    n_input = len(sites)
    mapping = reference_spelling(ctx, matrix, sites.chrom.unique(), what, names=data)
    sites['chrom'] = sites.chrom.map(lambda c: mapping.get(c, c))
    sites = sites.loc[sites.chrom.isin(chroms)].drop_duplicates().reset_index(drop=True)
    if n_input and not len(sites):
        raise ValueError(f"the {what} has {n_input} sites and none on the analysed chromosomes {chroms}: check how "
                         "the set spells its chromosomes and which chromosomes it covers")
    return sites, n_input


def run(ctx, inputs, params):
    matrix = inputs['matrix'][0]   # any analysed matrix: its chromosome names
    data = {str(c): int(n) for c, n in cooler.Cooler(matrix.uri).chromsizes.items()}
    chroms = [str(c) for c in params['chroms']] or list(data)
    # Site-pair generation keeps its own interval when the shared loop slots
    # take their default. Explicit bp bounds still select the generated pairs.
    params = dict(params)
    if params['min_distance'] is None:
        params['min_distance'] = 100_000
    if params['max_distance'] is None:
        params['max_distance'] = 2_000_000
    if params['min_distance'] > params['max_distance']:
        raise ValueError('min_distance must not exceed max_distance')
    if params.get('pairing_mode') == 'loop_anchors':
        return run_loop_anchors(ctx, one(inputs, 'primary_loops'), matrix, data, chroms, params)
    sites_obj = one(inputs, 'sites')
    sites, n_input = read_sites(ctx, sites_obj, matrix, data, chroms, 'site set')
    partner_obj = (inputs.get('partner_sites') or [None])[0]
    if partner_obj is None:
        loops = pairs_of(sites, int(params['min_distance']), int(params['max_distance']))
    else:
        partners, n_partner_input = read_sites(ctx, partner_obj, matrix, data, chroms, 'second site set')
        loops = cross_pairs_of(sites, partners, int(params['min_distance']), int(params['max_distance']))
    loops['feature_id'] = feature_ids(loops)
    facts = dict(source_set=sites_obj.object_id, source_matrix=matrix.object_id,
                 called_on=[dict(set=sites_obj.object_id, source=sites_obj.facts.get('source'))],
                 derivation=dict(method='cis pairs of 1D sites (coolpup.py pairwise mode)',
                                 min_distance=int(params['min_distance']), max_distance=int(params['max_distance']),
                                 distance='anchor midpoints, closed interval', n_sites_input=n_input,
                                 n_sites=len(sites), coordinate_system='0-based half-open'))
    stats = {'n_sites_input': n_input, 'n_sites': len(sites), 'n_pairs': len(loops)}
    if partner_obj is not None:
        facts['partner_set'] = partner_obj.object_id
        facts['called_on'].append(dict(set=partner_obj.object_id, source=partner_obj.facts.get('source')))
        facts['derivation'].update(
            method='cis pairs of one site of each of two 1D site sets (coolpup.py bedpe of the A x B combinations)',
            n_partner_sites_input=n_partner_input, n_partner_sites=len(partners))
        stats.update(n_partner_sites_input=n_partner_input, n_partner_sites=len(partners))
    path = write_table(ctx, 'loops.parquet', loops, facts)
    loops[BEDPE].to_csv(ctx.staging / 'loops.bedpe', sep='\t', index=False, header=False)
    return outputs({'loops': path}, facts={'loops': facts}, stats=stats)


def run_loop_anchors(ctx, primary, matrix, data, chroms, params):
    loops = read_table(primary.path)[0][BEDPE].copy()
    names = pd.unique(loops[['chrom1', 'chrom2']].astype(str).to_numpy().ravel())
    mapping = reference_spelling(ctx, matrix, names, 'primary loop set', names=data)
    for column in ('chrom1', 'chrom2'):
        loops[column] = loops[column].astype(str).map(lambda chrom: mapping.get(chrom, chrom))
    selected = loops.loc[loops.chrom1.eq(loops.chrom2) & loops.chrom1.isin(chroms)]
    pairs = loop_anchor_pairs(selected, params['min_distance'], params['max_distance'], params['direction'])
    pairs['feature_id'] = feature_ids(pairs)
    coords = pairs[BEDPE].drop_duplicates().sort_values(BEDPE)
    facts = dict(source_set=primary.object_id, source_matrix=matrix.object_id,
                 called_on=[dict(set=primary.object_id, source=primary.facts.get('source'))],
                 derivation=dict(method='loop_anchors', direction=params['direction'], exclude_partner=True,
                                 min_distance=params['min_distance'], max_distance=params['max_distance'],
                                 distance='anchor midpoints, closed interval', coordinate_system='0-based half-open'))
    path = write_table(ctx, 'loops.parquet', pairs, facts)
    coords.to_csv(ctx.staging / 'loops.bedpe', sep='\t', index=False, header=False)
    return outputs({'loops': path}, facts={'loops': facts}, stats={
        'n_loops_input': len(loops), 'n_pairs': len(coords), 'n_primary_target_links': len(pairs)})

"""compartment_edge_proximity: whether objects (changed segments, boundaries) sit at A/B compartment edges of a
reference track more often than chance, and (with a second track) at bins whose class changes between the tracks.

Inputs: track (a compartment track: an E1 table with a header, chrom/start/end/<track_column>, or a headerless BED of
classes, chrom start end label); condition_track (optional, the same layout, the compared condition's track);
objects (named files {name: BED}). Params: near_bp, track_column, null_draws, seed, against (the set every other set
is read against: its pairs are the first rows of pairs.tsv).

Classes: a numeric value is A where > 0 and B where < 0 (0 or missing: no class); a text label is A or B by its last
letter after trailing digits are removed ('A', 'Strong B', 'A1'); any other label is no class.

Edges: the junction of two bins of the track that are adjacent on the genome (one ends where the next starts), both
with a class, of opposite classes. The junction's position is the end of the left bin.

Per object: its window is [start - near_bp, end + near_bp] (a BED of width 1 or 0 is a point at start). It is read
where the window touches a classified bin of the track (otherwise it is left out: centromeres, filtered bins); it is at
an edge where an edge junction lies in the window. distance_bp: 0 at an edge (near_bp 0), else
the distance from the nearer end of the object to the nearest edge of its chromosome. With condition_track: the
object's bins (a point: the bins that end or start at it, or contain it; an interval: the bins overlapping the window)
classified in both tracks; it is at a switch where one of them has opposite classes in the two tracks.

Null (regioneR circularRandomizeRegions kind, Gel et al. 2016; as interval_class_overlap rotates classes): the classes
of the reference track are rotated by one uniform random offset along the classified bins of each chromosome (runs and
their order kept, the objects fixed), the edges recomputed at the same junctions, and the share at an edge counted
again; for the switch reading the switch flags are rotated the same way along the bins classified in both tracks.
Offsets per chromosome in sorted order, default_rng(seed).integers(0, bins of the chromosome, size=null_draws).
p = min(1, 2 min(p_above, p_below)), p_above = (1 + draws at or above the observed count) / (1 + draws).

Beside the null: the median distance, and per pair of sets a two-sided Fisher exact test of the at-edge (and
at-switch) counts (scipy.stats.fisher_exact); a set nested in another (every object of it in the other, by
coordinates) is tested against the rest of the other (comparison column), as anchor_overlap does. No genome-wide share
of bins is given as background: a bin has two junctions and a point one, so the share of bins at an edge is not the
chance level of points or of segments of another length. The rotation keeps each object's own shape.

Outputs: objects.tsv (one row per object), sets.tsv (one row per set: the summary), pairs.tsv (set against set)."""
import gzip

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from _blocks import count_blocks, difference_columns
from _hic import Timer, _bare, read_job, write_result
from _tracks import ab_class, read_class_track

TAIL = 0.025


def read_objects(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as fh:
        for line in fh:
            if line.startswith(('#', 'track', 'browser')) or not line.strip():
                continue
            f = line.rstrip('\n').split('\t') if '\t' in line else line.split()
            try:
                rows.append((f[0], int(float(f[1])), int(float(f[2]))))
            except (ValueError, IndexError):
                continue            # a header line
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end'])


class Chrom:
    """One chromosome of the reference track: classified bins in order, the junctions of adjacent classified bins."""

    def __init__(self, bins):
        b = bins[bins.cls != 0].sort_values('start')
        self.start = b.start.to_numpy(np.int64)
        self.end = b.end.to_numpy(np.int64)
        self.cls = b.cls.to_numpy(np.int8)
        adjacent = self.end[:-1] == self.start[1:]
        self.left = np.flatnonzero(adjacent)                 # junction j joins classified bins left[j], left[j] + 1
        self.x = self.end[self.left]                         # its position
        self.edge = self.cls[self.left] != self.cls[self.left + 1]
        self.edges = self.x[self.edge]

    def rotated_edges(self, offsets):
        """(draws, junctions) bool: edge flags with the classes rotated by each offset along the classified bins."""
        n = len(self.cls)
        idx = (np.arange(n)[None, :] - offsets[:, None]) % n
        rot = self.cls[idx]
        return rot[:, self.left] != rot[:, self.left + 1]


def windows(obj, near):
    point = (obj.end - obj.start) <= 1
    lo = obj.start.to_numpy(np.int64) - near
    hi = np.where(point, obj.start, obj.end).astype(np.int64) + near
    return lo, hi, point.to_numpy()


def distances(s, e, edges):
    """Distance of [s, e] to the nearest edge (0 when one lies inside), nan when the chromosome has none."""
    if not len(edges):
        return np.full(len(s), np.nan)
    i = np.searchsorted(edges, s, side='left')
    inside = (i < len(edges)) & (edges[np.minimum(i, len(edges) - 1)] <= e)
    left = np.where(i > 0, s - edges[np.maximum(i - 1, 0)], np.inf)
    j = np.searchsorted(edges, e, side='right')
    right = np.where(j < len(edges), edges[np.minimum(j, len(edges) - 1)] - e, np.inf)
    return np.where(inside, 0.0, np.minimum(left, right)).astype(float)


def tails(observed, null):
    above = (1 + int((null >= observed).sum())) / (1 + null.size)
    below = (1 + int((null <= observed).sum())) / (1 + null.size)
    return min(1.0, 2 * min(above, below))


def set_pairs(table, keys, cond):
    """pairs.tsv: every two sets against each other (a set nested in another against the rest of it, two sets that
    share some objects each on the objects it holds alone), per reading: counts, shares, Fisher and the block interval
    of the share difference. `table` the per-object table (objects.tsv), `keys` {set: {(bare chrom, start, end)}}."""
    pairs = []
    names = list(keys)
    key_of = lambda t: pd.Series(list(zip(t.chrom.map(_bare), t.start, t.end)), index=t.index)
    # every chromosome of the read objects, drawn once for every pair (_blocks), per reading
    universe = {at_col: sorted({str(c) for c in table.loc[table[n_col].astype(bool), 'chrom']})
                for n_col, at_col in (('read', 'at_edge'), ('read_switch', 'at_switch')) if n_col in table.columns}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            # a set nested in another (all its objects in it, by coordinates) is set against the rest of it; two sets
            # that share some objects, each with objects of its own, are set against each other on the objects each
            # holds alone (the two sides of the table do not hold the same objects)
            if keys[x] < keys[y]:
                first, second, alone = x, y, False
            elif keys[y] < keys[x]:
                first, second, alone = y, x, False
            else:
                first, second, alone = x, None, bool(keys[x] & keys[y]) and keys[x] != keys[y]
            for reading, n_col, at_col in [('edge', 'read', 'at_edge')] + (
                    [('switch', 'read_switch', 'at_switch')] if cond else []):
                if second is None:
                    ta, tb, comparison = table[table.set == x], table[table.set == y], f'{x} vs {y}'
                    sa, sb = x, y
                    if alone:
                        ta, tb = ta[~key_of(ta).isin(keys[y])], tb[~key_of(tb).isin(keys[x])]
                        comparison += f', each on the objects it holds alone ({len(keys[x] & keys[y])} shared left out)'
                else:
                    tb = table[table.set == second]
                    tb = tb[~key_of(tb).isin(keys[first])]
                    ta, comparison = table[table.set == first], f'{first} vs the rest of {second}'
                    sa, sb = first, second
                ra, rb = ta[ta[n_col].astype(bool)], tb[tb[n_col].astype(bool)]
                ax, nx, ay, ny = int(ra[at_col].sum()), len(ra), int(rb[at_col].sum()), len(rb)
                if nx and ny:
                    odds, pv = fisher_exact([[ax, nx - ax], [ay, ny - ay]])
                else:
                    odds, pv = np.nan, np.nan
                spread = difference_columns(count_blocks(list(ra.chrom.astype(str)), ra[at_col].to_numpy() == 1),
                                            count_blocks(list(rb.chrom.astype(str)), rb[at_col].to_numpy() == 1),
                                            universe.get(at_col))
                pairs.append({'reading': reading, 'set_a': sa, 'set_b': sb, 'comparison': comparison, 'at_a': ax,
                              'read_a': nx, 'at_b': ay, 'read_b': ny, 'share_a': ax / nx if nx else np.nan,
                              'share_b': ay / ny if ny else np.nan, 'odds_ratio': odds, 'p_fisher': pv, **spread})
    return pd.DataFrame(pairs, columns=['reading', 'set_a', 'set_b', 'comparison', 'at_a', 'read_a', 'at_b', 'read_b',
                                         'share_a', 'share_b', 'odds_ratio', 'p_fisher', 'share_difference',
                                         'share_difference_block_low', 'share_difference_block_high',
                                         'share_difference_blocks'])


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    near = int(p['near_bp'])
    if near < 0:
        raise ValueError(f'near_bp is a distance in bp (0 or more), got {near}')
    draws = int(p['null_draws'])
    track_in = job['inputs']['track']
    if isinstance(track_in, list):
        if len(track_in) != 1:
            raise ValueError(f'compartment_edge_proximity reads one reference track; got {len(track_in)} '
                             f'({", ".join(x["label"] for x in track_in)}): give one (result.table(sample)) or a '
                             'compartment_baseline result')
        track_in = track_in[0]['path']
    track = read_class_track(track_in, p['track_column'])
    track['cls'] = ab_class(track.value)
    track['bare'] = track.chrom.map(_bare)
    cond = None
    cond_in = job['inputs'].get('condition_track')
    if isinstance(cond_in, list):
        if len(cond_in) != 1:
            raise ValueError('condition_track: give one track')
        cond_in = cond_in[0]['path']
    if cond_in:
        c = read_class_track(cond_in, p['track_column'])
        c['cls2'] = ab_class(c.value)
        c['bare'] = c.chrom.map(_bare)
        track = track.merge(c[['bare', 'start', 'end', 'cls2']], on=['bare', 'start', 'end'], how='left')
        track['cls2'] = track.cls2.fillna(0).astype(np.int8)
        cond = True
    objects = {str(k): read_objects(v) for k, v in job['inputs']['objects'].items()}
    for name, o in objects.items():
        o['bare'] = o.chrom.map(_bare)
    chroms = sorted(set(track.bare[track.cls != 0]))
    rng = np.random.default_rng(int(p['seed']))
    offsets, offsets2, ref, both = {}, {}, {}, {}
    for ch in chroms:
        ref[ch] = Chrom(track[track.bare == ch])
        offsets[ch] = rng.integers(0, len(ref[ch].cls), size=draws)
    if cond:
        rng2 = np.random.default_rng([int(p['seed']), 2])
        for ch in chroms:
            b = track[(track.bare == ch) & (track.cls != 0) & (track.cls2 != 0)].sort_values('start')
            if len(b):
                both[ch] = (b.start.to_numpy(np.int64), b.end.to_numpy(np.int64),
                            (b.cls != b.cls2).to_numpy())
                offsets2[ch] = rng2.integers(0, len(b), size=draws)

    rows, set_rows = [], []
    null_edge = {n: np.zeros(draws, np.int64) for n in objects}
    null_switch = {n: np.zeros(draws, np.int64) for n in objects}
    for name, obj in objects.items():
        for ch, o in obj.groupby('bare', sort=False):
            lo, hi, point = windows(o, near)
            frame = o[['chrom', 'start', 'end']].copy()
            frame['set'] = name
            frame['read'] = False
            frame['at_edge'] = np.nan
            frame['distance_bp'] = np.nan
            if cond:
                frame['read_switch'] = False
                frame['at_switch'] = np.nan
            if ch in ref:
                r = ref[ch]
                a = np.searchsorted(r.x, lo, side='left')
                b = np.searchsorted(r.x, hi, side='right')
                # read where the window touches a classified bin (the bins do not move under the rotation)
                read = np.searchsorted(r.start, hi, side='right') > np.searchsorted(r.end, lo, side='left')
                cs = np.concatenate([[0], np.cumsum(r.edge)])
                at = (cs[b] - cs[np.minimum(a, b)]) > 0
                frame['read'] = read
                frame['at_edge'] = np.where(read, at.astype(float), np.nan)
                s = o.start.to_numpy(np.int64)
                e = np.where(point, s, o.end.to_numpy(np.int64))
                frame['distance_bp'] = np.where(read, distances(s, e, r.edges), np.nan)
                if read.any() and draws and len(r.x):
                    flags = r.rotated_edges(offsets[ch])
                    csn = np.concatenate([np.zeros((draws, 1), np.int64), np.cumsum(flags, axis=1)], axis=1)
                    null_edge[name] += ((csn[:, b[read]] - csn[:, np.minimum(a, b)[read]]) > 0).sum(axis=1)
            if cond and ch in both:
                bs, be, sw = both[ch]
                # the object's bins: a point the bins that touch it, an interval the bins overlapping its window
                blo = np.where(point, lo, lo + 1)
                bhi = np.where(point, hi, hi - 1)
                a = np.searchsorted(be, blo, side='left')        # first bin with end >= blo
                b = np.searchsorted(bs, bhi, side='right')       # bins with start <= bhi
                read = b > a
                cs = np.concatenate([[0], np.cumsum(sw)])
                at = (cs[b] - cs[np.minimum(a, b)]) > 0
                frame['read_switch'] = read
                frame['at_switch'] = np.where(read, at.astype(float), np.nan)
                if read.any() and draws:
                    n = len(sw)
                    idx = (np.arange(n)[None, :] - offsets2[ch][:, None]) % n
                    csn = np.concatenate([np.zeros((draws, 1), np.int64), np.cumsum(sw[idx], axis=1)], axis=1)
                    null_switch[name] += ((csn[:, b[read]] - csn[:, a[read]]) > 0).sum(axis=1)
            rows.append(frame)
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=['chrom', 'start', 'end', 'set', 'read', 'at_edge', 'distance_bp'])

    for name in objects:
        t = table[table.set == name]
        n_read = int(t.read.sum())
        at = int(np.nansum(t.at_edge))
        share = at / n_read if n_read else np.nan
        null = null_edge[name]
        null_mean = float(null.mean()) / n_read if n_read and draws else np.nan
        row = {'set': name, 'objects': len(t), 'objects_read': n_read, 'objects_left_out': len(t) - n_read,
               'at_edge': at, 'edge_share': share, 'edge_null_mean': null_mean,
               'edge_null_low': float(np.quantile(null, TAIL)) / n_read if n_read and draws else np.nan,
               'edge_null_high': float(np.quantile(null, 1 - TAIL)) / n_read if n_read and draws else np.nan,
               'edge_fold': share / null_mean if n_read and draws and null_mean > 0 else np.nan,
               'p_edge': tails(at, null) if n_read and draws else np.nan,
               'distance_median_bp': float(t.distance_bp.median()) if n_read else np.nan}
        if cond:
            n2 = int(t.read_switch.sum())
            at2 = int(np.nansum(t.at_switch))
            null2 = null_switch[name]
            share2 = at2 / n2 if n2 else np.nan
            m2 = float(null2.mean()) / n2 if n2 and draws else np.nan
            row.update({'objects_read_switch': n2, 'at_switch': at2, 'switch_share': share2,
                        'switch_null_mean': m2,
                        'switch_null_low': float(np.quantile(null2, TAIL)) / n2 if n2 and draws else np.nan,
                        'switch_null_high': float(np.quantile(null2, 1 - TAIL)) / n2 if n2 and draws else np.nan,
                        'switch_fold': share2 / m2 if n2 and draws and m2 > 0 else np.nan,
                        'p_switch': tails(at2, null2) if n2 and draws else np.nan})
        set_rows.append(row)
    sets = pd.DataFrame(set_rows)

    against = p.get('against')
    if against is not None and against not in objects:
        raise ValueError(f'against={against!r} is not a set of this call ({", ".join(objects)})')
    pairs = set_pairs(table, {n: set(zip(objects[n].bare, objects[n].start, objects[n].end))
                              for n in sorted(objects, key=lambda n: n != against)}, cond)

    table.to_csv(out / 'objects.tsv', sep='\t', index=False, float_format='%.6g')
    sets.to_csv(out / 'sets.tsv', sep='\t', index=False, float_format='%.6g')
    pairs.to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.6g')
    widths = (track.end - track.start)
    facts = {'near_bp': near, 'track_bin_bp': int(widths.median()) if len(widths) else None,
             'track_bins_classified': int((track.cls != 0).sum()),
             'junctions': int(sum(len(r.x) for r in ref.values())),
             'edges': int(sum(int(r.edge.sum()) for r in ref.values())),
             'chromosomes': len(ref), 'condition_track': bool(cond), 'null_draws': draws,
             'objects_left_out': {r['set']: int(r['objects_left_out']) for r in set_rows if r['objects_left_out']},
             'seconds': timer.seconds()}
    notes = []
    if facts['objects_left_out']:
        notes.append('objects with no two adjacent classified bins in their window are left out: '
                     + ', '.join(f'{k} {v}' for k, v in facts['objects_left_out'].items()))
    write_result(job, tables={'objects': out / 'objects.tsv', 'sets': out / 'sets.tsv', 'pairs': out / 'pairs.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()

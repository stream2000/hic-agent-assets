"""compartment_segments: the A and B segments of one compartment track (runs of adjacent bins of one class), each cut
into a centre and two edges, as interval tables a per-bin track is read over (site_track_profile scale_regions).

Inputs: track (a compartment track: an E1 table with a header, chrom/start/end/<track_column>, or a headerless BED of
classes, chrom start end label). Params: track_column, min_bins, pieces, require_bounded.

Classes: _tracks.ab_class, as compartment_edge_proximity (a number by its sign, a label by its last letter, a missing
mark no class).

Runs: per chromosome, bins sorted by start; a run is a stretch of bins of one class each starting where the previous
one ends. A run is bounded on a side when the bin next to it on that side is adjacent (no gap) and of the other
class; a run at a chromosome end, a gap of the track or an unclassified bin is not bounded there.

Segments: the runs of min_bins bins or more, bounded on both sides with require_bounded. Each is cut into `pieces`
equal parts at bin boundaries (part i ends at bin round(i * n / pieces)); the edges are the first and the last part,
the centre the middle part (an odd number of pieces) or the middle two (an even number). pieces 5: the middle fifth
against the outer fifths; 3: thirds; 4: the middle half against the outer quarters.

Outputs: segments.tsv (every run, with whether it is used and why not); classes.tsv (per class: runs, segments,
bins in runs and in segments, median length); per class <A|B>_whole.tsv, <A|B>_centre.tsv, <A|B>_edge.tsv (chrom,
start, end, name; an edge table has two rows per segment, its two ends, named after the segment)."""
import numpy as np
import pandas as pd

from _hic import Timer, chromosome_parts, read_job, write_result
from _tracks import ab_class, read_class_track


def runs(chrom, part):
    """Rows of one chromosome's runs (bins sorted by start): class, bounds, bins, bounded on each side."""
    part = part.sort_values('start')
    start, end, cls = part.start.to_numpy(np.int64), part.end.to_numpy(np.int64), part.cls.to_numpy(np.int8)
    n = len(part)
    cut = np.flatnonzero((end[:-1] != start[1:]) | (cls[:-1] != cls[1:])) + 1
    edges = np.r_[0, cut, n]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        c = int(cls[a])
        if c == 0:
            continue
        left = a > 0 and end[a - 1] == start[a] and cls[a - 1] == -c
        right = b < n and end[b - 1] == start[b] and cls[b] == -c
        rows.append({'chrom': chrom, 'start': int(start[a]), 'end': int(end[b - 1]), 'class': 'A' if c > 0 else 'B',
                     'bins': int(b - a), 'bounded_left': bool(left), 'bounded_right': bool(right),
                     '_bins': (start[a:b], end[a:b])})
    return rows


def pieces_of(n, k):
    """Bin index bounds [(lo, hi)] of the k parts of a run of n bins."""
    b = [int(round(i * n / k)) for i in range(k + 1)]
    return list(zip(b[:-1], b[1:]))


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    k, min_bins = int(p['pieces']), int(p['min_bins'])
    if k < 3:
        raise ValueError(f'pieces is the number of equal parts a segment is cut into, 3 or more (a centre between two '
                         f'edges), got {k}')
    if min_bins < k:
        raise ValueError(f'min_bins {min_bins} is below pieces {k}: a segment of fewer bins than pieces has a part with '
                         f'no bin; set min_bins to {k} or more')
    bounded = str(p['require_bounded']).lower() not in ('false', '0', 'no', 'none')
    track_in = job['inputs']['track']
    if isinstance(track_in, list):
        if len(track_in) != 1:
            raise ValueError(f'compartment_segments reads one track; got {len(track_in)} '
                             f'({", ".join(x["label"] for x in track_in)}): give one (result.table(sample)) or a '
                             'compartment_baseline result')
        track_in = track_in[0]['path']
    track = read_class_track(track_in, p['track_column'])
    track['cls'] = ab_class(track.value)
    if not (track.cls != 0).any():
        raise ValueError(f'track {track_in}: no bin has a class (column {p["track_column"]})')

    all_runs = []
    for chrom, part in track.groupby('chrom', sort=False):
        all_runs += runs(chrom, part)
    centre_idx = [k // 2] if k % 2 else [k // 2 - 1, k // 2]
    sets = {f'{c}_{w}': [] for c in 'AB' for w in ('whole', 'centre', 'edge')}
    for r in all_runs:
        why = []
        if r['bins'] < min_bins:
            why.append(f'fewer than {min_bins} bins')
        if bounded and not (r['bounded_left'] and r['bounded_right']):
            why.append('not bounded by the other class on both sides')
        r['used'] = not why
        r['why_not'] = '; '.join(why)
        bs, be = r.pop('_bins')
        if not r['used']:
            continue
        name = f"{r['chrom']}:{r['start']}-{r['end']}"
        parts = pieces_of(r['bins'], k)
        c = r['class']
        sets[f'{c}_whole'].append((r['chrom'], r['start'], r['end'], name))
        lo, hi = parts[centre_idx[0]][0], parts[centre_idx[-1]][1]
        sets[f'{c}_centre'].append((r['chrom'], int(bs[lo]), int(be[hi - 1]), name))
        for lo, hi in (parts[0], parts[-1]):
            sets[f'{c}_edge'].append((r['chrom'], int(bs[lo]), int(be[hi - 1]), name))

    seg = pd.DataFrame(all_runs, columns=['chrom', 'start', 'end', 'class', 'bins', 'bounded_left', 'bounded_right',
                                          'used', 'why_not'])
    seg.to_csv(out / 'segments.tsv', sep='\t', index=False)
    tables = {'classes': out / 'classes.tsv', 'segments': out / 'segments.tsv'}
    for name, rows in sets.items():
        path = out / f'{name}.tsv'
        pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'name']).to_csv(path, sep='\t', index=False)
        tables[name] = path

    classes, notes = [], []
    for c in 'AB':
        s = seg[seg['class'] == c]
        u = s[s.used]
        classes.append({'class': c, 'runs': len(s), 'segments': len(u), 'bins_in_runs': int(s.bins.sum()),
                        'bins_in_segments': int(u.bins.sum()),
                        'share_bins_in_segments': float(u.bins.sum() / s.bins.sum()) if len(s) else np.nan,
                        'median_length_bp': float((u.end - u.start).median()) if len(u) else np.nan,
                        'short': int((s.bins < min_bins).sum()),
                        'unbounded': int((~(s.bounded_left & s.bounded_right)).sum())})
    pd.DataFrame(classes).to_csv(out / 'classes.tsv', sep='\t', index=False, float_format='%.6g')
    for r in classes:
        notes.append(f"{r['class']}: {r['segments']} segments of {r['runs']} runs ({r['short']} shorter than {min_bins} "
                     f"bins, {r['unbounded']} not bounded on both sides{'' if bounded else ', kept'}); they hold "
                     f"{r['share_bins_in_segments']:.0%} of the class's bins in runs")
    notes.append(f'centre: the middle {"part" if k % 2 else "two parts"} of {k}; edges: the first and the last part '
                 f'(two rows per segment in the edge tables)')
    facts = {'pieces': k, 'min_bins': min_bins, 'require_bounded': bounded,
             'segments': {r['class']: r['segments'] for r in classes},
             'chromosome_parts': chromosome_parts(track.chrom.unique()), 'seconds': timer.seconds()}
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

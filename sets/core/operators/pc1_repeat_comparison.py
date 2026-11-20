"""Coordinate-aligned Pearson r and A/B switching, with explicit zero policy."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import COORDS, output, read_table, write_json, write_table


def compare(a, b, zero='A'):
    frame = a[COORDS + ['E1']].merge(b[COORDS + ['E1']], on=COORDS,
                                    suffixes=('_a', '_b'), validate='one_to_one')
    valid = np.isfinite(frame.E1_a) & np.isfinite(frame.E1_b)
    if zero == 'exclude':
        valid &= frame.E1_a.ne(0) & frame.E1_b.ne(0)
    elif zero not in ('A', 'B'):
        raise ValueError('zero must be A, B or exclude')
    if valid.sum() < 3:
        raise ValueError('Insufficient common PC1 bins (need at least 3)')
    x, y = frame.loc[valid, 'E1_a'].to_numpy(), frame.loc[valid, 'E1_b'].to_numpy()
    labels = (lambda v: v >= 0) if zero == 'A' else (lambda v: v > 0)
    r = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(r):
        raise ValueError('Pearson r is undefined on constant PC1 tracks')
    return dict(r=r, label_difference=float(np.mean(labels(x) != labels(y))), n_valid=int(valid.sum()))


def run(ctx, inputs, params):
    tracks = {obj.facts['sample']: read_table(obj.path)[0] for obj in inputs['tracks']}
    if params['chroms']:
        tracks = {s: t.loc[t.chrom.isin(params['chroms'])] for s, t in tracks.items()}
    membership = {s: g for g, members in params['groups'].items() for s in members}
    rows = []
    for a, b in combinations(tracks, 2):
        replicate = a in membership and b in membership and membership[a] == membership[b]
        rows.append(dict(sample_a=a, sample_b=b, replicate=replicate,
                         **compare(tracks[a], tracks[b], params['zero'])))
    frame = pd.DataFrame(rows)
    repeats = frame.loc[frame.replicate]
    limits = dict(min_r=float(repeats.r.min()), max_label_difference=float(repeats.label_difference.max())) if len(repeats) else None
    frame['within_replicate_limits'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    if limits:
        select = ~frame.replicate
        frame.loc[select, 'within_replicate_limits'] = (frame.loc[select, 'r'] >= limits['min_r']) & (frame.loc[select, 'label_difference'] <= limits['max_label_difference'])
    facts = dict(replicate_limits=limits, zero=params['zero'], groups=params['groups'],
                 sources={obj.facts['sample']: obj.object_id for obj in inputs['tracks']},
                 missing_policy='exact shared coordinates; jointly finite PC1',
                 baseline_status='available' if limits else 'no_replicate_pairs')
    write_json(ctx, 'summary.json', facts)
    return output('comparison', write_table(ctx, 'pc1_comparison.parquet', frame, facts, tsv=True), facts=facts)

"""Merge touching selected bins; preserve source selection and sign mixture."""
import numpy as np
import pandas as pd

from ._common import COORDS, one, outputs, read_table, write_table

SEGMENT_COLUMNS = COORDS + ['condition', 'segment_id', 'n_bins', 'mean', 'peak_value', 'peak_position', 'direction', 'selection_samples']


def segments(bins, min_segment_bins=1, merge_direction='any', selection_samples=()):
    if min_segment_bins < 1 or merge_direction not in ('any', 'same'):
        raise ValueError('positive min_segment_bins and merge_direction any|same required')
    result = []
    selected = bins.loc[bins.selected].sort_values(['condition']+COORDS)
    for (condition, chrom), frame in selected.groupby(['condition', 'chrom'], sort=False, observed=True):
        current = []
        def flush():
            if len(current) < min_segment_bins:
                return
            vals = np.array([row.mean for row in current])
            peak = int(np.argmax(abs(vals)))
            start, end = int(current[0].start), int(current[-1].end)
            direction = current[0].direction if len({row.direction for row in current}) == 1 else 'mixed'
            result.append(dict(chrom=str(chrom), start=start, end=end, condition=condition,
                segment_id=f'{chrom}:{start}-{end}:{condition}', n_bins=len(current), mean=float(vals.mean()),
                peak_value=float(vals[peak]), peak_position=int(current[peak].start), direction=direction,
                selection_samples=','.join(selection_samples)))
        for row in frame.itertuples():
            if current and (row.start != current[-1].end or merge_direction == 'same' and row.direction != current[-1].direction):
                flush()
                current = []
            current.append(row)
        flush()
    return pd.DataFrame(result, columns=SEGMENT_COLUMNS)


def run(ctx, inputs, params):
    obj = one(inputs, 'bins')
    bins, meta = read_table(obj.path)
    facts = {**meta, **obj.facts, 'min_segment_bins': params['min_segment_bins'],
        'merge_direction': params['merge_direction'], 'coordinate_system': '0-based half-open',
        'peak_rule': 'largest absolute selected-bin mean, excludes segment end (half-open)'}
    frame = segments(bins, params['min_segment_bins'], params['merge_direction'], facts['selection_samples'])
    dest = 'result/reference_drf_segments/'
    (ctx.staging/dest).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, dest+'segments.parquet', frame, facts, tsv=True)
    return outputs({'segments': path}, facts={'segments': facts}, stats={'n_segments': len(frame)})

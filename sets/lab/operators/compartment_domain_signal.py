"""Processed continuous signal on fixed domains: coverage-weighted finite support, never zero-imputed."""
import numpy as np
import pandas as pd
from ._common import COORDS, one, outputs, read_table, write_table
from .compartment_domain_coverage import validate_intervals


def measure_signal(annotations, signal):
    validate_intervals(signal)
    signal = signal[COORDS + ['value']].drop_duplicates().copy()
    signal['value'] = pd.to_numeric(signal.value, errors='raise')
    if np.isinf(signal.value).any():
        raise ValueError('processed signal must be finite or missing, never infinite')
    for _, group in signal.groupby('chrom'):
        ordered = group.sort_values(['start', 'end'])
        if (ordered.start.to_numpy()[1:] < ordered.end.to_numpy()[:-1]).any():
            raise ValueError('processed signal has overlapping nonidentical intervals; supply one value per base')
    rows = []
    for d in annotations.itertuples():
        part = signal.loc[signal.chrom.eq(d.chrom) & signal.start.lt(d.end) & signal.end.gt(d.start)]
        support = np.minimum(part.end, d.end) - np.maximum(part.start, d.start)
        valid = np.isfinite(part.value)
        bp = int(support[valid].sum())
        rows.append(dict(feature_id=d.feature_id, chrom=d.chrom, start=d.start, end=d.end,
                         value=float((part.value[valid] * support[valid]).sum() / bp) if bp else np.nan,
                         n_valid=bp, n_total=d.end-d.start, covered_bp=int(support.sum()),
                         missing_signal_bp=int(support[~valid].sum()),
                         uncovered_bp=int(d.end-d.start-support.sum()), support_fraction=bp/(d.end-d.start)))
    return pd.DataFrame(rows)


def run(ctx, inputs, params):
    ref, obj = one(inputs, 'domains'), one(inputs, 'signal')
    if obj.facts.get('coordinate_system') != '0-based-half-open':
        raise ValueError('processed signal must explicitly declare coordinate_system=0-based-half-open')
    if not all(obj.facts.get(k) for k in ('sample','signal_unit','signal_normalization')):
        raise ValueError('processed signal must declare sample, signal_unit and signal_normalization')
    coords = read_table(obj.path)[0]
    # External adapters keep measurements beside coordinates without losing source row identity.
    if 'value' not in coords:
        side = read_table(obj.path.parent / 'annotations.parquet')[0]
        source_column = 'value'
        if source_column not in side:
            raise ValueError('processed signal adapter needs options.columns.value or a value column')
        coords['value'] = side[source_column].to_numpy()
    frame = measure_signal(read_table(ref.path)[0], coords)
    frame = frame.assign(sample=obj.facts['sample'], condition=obj.facts['condition'],
                         replicate=obj.facts.get('replicate'), metric='processed_signal',
                         signal_unit=obj.facts['signal_unit'],
                         signal_name=obj.facts.get('signal_name') or 'signal')
    where = 'result/compartment_domain_signal/' + obj.facts['sample']
    (ctx.staging / where).mkdir(parents=True)
    meta = dict(obj.facts, reference_set=ref.facts['reference_set'], source_signal=obj.object_id,
                definition='sum(value * overlap_bp) / finite_support_bp; missing support excluded, reported')
    return outputs({'values': write_table(ctx, where + '/values.parquet', frame, meta, tsv=True)}, {'values': meta})

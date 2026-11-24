"""The rows of a per-condition domain set that belong to the sample being measured.

A boundary set made by condition_boundaries holds the boundaries of every condition and window (columns condition and
window_bp). A sample is measured on the domains of its own condition (its condition fact) at the window of the step;
any other set is read as it is, the same fixed domains for every sample."""
from pathlib import Path

from hicagent.asset_api import StepInput

from ._common import one, read_table, write_table


def own_rows(ctx, inputs, params, slot='domains', matrix_slot='matrix'):
    """inputs with `slot` replaced by the rows of the sample's condition and window, when the set is per condition."""
    domains = one(inputs, slot)
    if not domains.facts.get('per_condition'):
        return inputs
    frame, meta = read_table(domains.path)
    condition = one(inputs, matrix_slot).facts.get('condition')
    keep = frame.condition.astype(str).eq(str(condition))
    window = params.get('window')
    if window is not None and 'window_bp' in frame:
        keep &= frame.window_bp.eq(int(window))
    if not keep.any():
        raise ValueError(f'the per-condition domain set has no boundaries for condition {condition!r}'
                         + (f' at window {int(window)}' if window is not None else '')
                         + f' (it holds {", ".join(sorted(map(str, frame.condition.unique())))})')
    name = f'own_{slot}_{condition}.parquet'
    path = write_table(type('Scratch', (), {'staging': Path(ctx.tmp)})(), name,
                       frame.loc[keep].drop(columns=['condition', 'window_bp']).reset_index(drop=True), meta)
    own = StepInput(domains.object_id, domains.type, path, None, dict(domains.facts, condition=condition))
    return dict(inputs, **{slot: [own]})

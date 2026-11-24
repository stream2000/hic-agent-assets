"""Measure fixed loops: per-sample O/E at each loop and its shifted controls (measure_features' loop mode)."""
from . import measure_features
from ._relocate import relocate


def run(ctx, inputs, params):
    if params.get('common_support') == 'pixel':
        raise ValueError('loop_pileup: pixel is the site rule; with loops use center, window or independent')
    motif_class = params.get('motif_class') or ''
    labels = inputs.get('motif_labels') or []
    if motif_class and motif_class not in ('convergent', 'divergent', 'tandem', 'tandem_forward',
                                          'tandem_reverse', 'not_oriented'):
        raise ValueError(f'loop_pileup: unknown motif class {motif_class!r}')
    if bool(labels) != bool(motif_class):
        raise ValueError('loop_pileup: motif_class needs a loop set and its motif_labels table')
    result = measure_features.run(ctx, {'matrices': inputs['matrices'], 'expecteds': inputs['expecteds'],
                                        'reference_set': inputs['loops'], 'motif_labels': labels}, dict(params, feature_kind='loop'))
    relocate(ctx, result, 'measure_features', 'measure_loops')
    # A depth draw writes result/measure_loops/depth_seed<n>/ whatever the result_key; two position sets measured
    # on the same draw (e.g. the fixed positions and the union of calls) would then write the same files. With an
    # analysis name (result_key other than primary) the draw goes one level down: <result_key>/depth_seed<n>/.
    key = params.get('result_key') or 'primary'
    if params.get('depth_seed') is not None and key != 'primary':
        seed = f"depth_seed{params['depth_seed']}"
        (ctx.staging / 'result/measure_loops' / key).mkdir(parents=True, exist_ok=True)
        relocate(ctx, result, f'measure_loops/{seed}', f'measure_loops/{key}/{seed}')
    # The loop mode's unused list names the boundary-mode parameters, which this operator does not have.
    result.stats.pop('unused_params', None)
    return result

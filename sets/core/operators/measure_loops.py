"""Measure fixed loops: per-sample O/E at each loop and its shifted controls (measure_features' loop mode); with sites
bound instead of loops, on-diagonal pileups at the 1D sites and the insulation strength there (_site_pileup)."""
from . import _site_pileup, measure_features
from ._relocate import relocate


def run(ctx, inputs, params):
    if bool(inputs.get('loops')) == bool(inputs.get('sites')):
        raise ValueError('measure_loops: bind either loops (a loop set: pileups at loops) or sites (1D positions: '
                         'on-diagonal pileups at the sites), not both or neither')
    if inputs.get('loops') and params.get('common_support') == 'pixel':
        raise ValueError('measure_loops: pixel is the site rule; with loops use center, window or independent')
    if inputs.get('sites') and params.get('site_summary'):
        raise ValueError('measure_loops: site_summary summarises the pairs of each anchor and is read with loops '
                         '(e.g. site pairs), not with sites')
    if inputs.get('sites'):
        result = _site_pileup.run(ctx, inputs, params)
    else:
        result = measure_features.run(ctx, {'matrices': inputs['matrices'], 'expecteds': inputs['expecteds'],
                                        'reference_set': inputs['loops']}, dict(params, feature_kind='loop'))
    relocate(ctx, result, 'measure_features', 'measure_loops')
    # A depth draw writes result/measure_loops/depth_seed<n>/ whatever the result_key; two position sets measured
    # on the same draw (e.g. the fixed positions and the union of calls) would then write the same files. With an
    # analysis name (result_key other than primary) the draw goes one level down: <result_key>/depth_seed<n>/.
    key = params.get('result_key') or 'primary'
    if params.get('depth_seed') is not None and key != 'primary':
        seed = f"depth_seed{params['depth_seed']}"
        (ctx.staging / 'result/measure_loops' / key).mkdir(parents=True, exist_ok=True)
        relocate(ctx, result, f'measure_loops/{seed}', f'measure_loops/{key}/{seed}')
    # The loop mode's unused list names the boundary-mode parameters, which this action does not have.
    if not inputs.get('sites'):
        result.stats.pop('unused_params', None)
    return result

"""On-diagonal pileups at 1D sites (_site_pileup), the site analysis that measure_loops carried when sites were bound instead of loops."""
from . import _site_pileup
from ._relocate import relocate


def run(ctx, inputs, params):
    if not inputs.get('sites'):
        raise ValueError('site_pileup: bind the sites (1D positions: on-diagonal pileups at the sites)')
    result = _site_pileup.run(ctx, inputs, params)
    relocate(ctx, result, 'measure_features', 'measure_loops')
    key = params.get('result_key') or 'primary'
    if params.get('depth_seed') is not None and key != 'primary':
        seed = f"depth_seed{params['depth_seed']}"
        (ctx.staging / 'result/measure_loops' / key).mkdir(parents=True, exist_ok=True)
        relocate(ctx, result, f'measure_loops/{seed}', f'measure_loops/{key}/{seed}')
    return result

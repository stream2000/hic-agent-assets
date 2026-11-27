"""Expected contacts of one sample, the O/E denominator: cis (contact_type=cis, cooltools expected_cis: one balanced
average per region and distance, the balanced values masked near the diagonal as the weight column was balanced)
or trans (contact_type=trans, cooltools expected_trans: one balanced average per pair of view regions on different
chromosomes; there is no distance and no diagonal in a trans block). Same view, weight and chromosomes either way.
contact_decay reads the cis table from here too."""
import cooler
import cooltools
import numpy as np
from ._common import one, output, write_table
from .overview_science import diagonal_mask, view_for

CIS_ONLY = ('ignore_diags', 'smooth', 'aggregate_smoothed', 'smooth_sigma', 'intra_only')


def cis(clr, view, params, nproc):
    table = cooltools.expected_cis(
        clr, view_df=view, clr_weight_name=params['weight'], ignore_diags=params['ignore_diags'],
        smooth=params['smooth'], aggregate_smoothed=params['aggregate_smoothed'],
        smooth_sigma=params['smooth_sigma'], intra_only=params['intra_only'],
        chunksize=params['chunksize'], nproc=nproc)
    if params['weight'] is None:
        mask, source = 0, 'raw counts use no balancing mask'
    else:
        mask, source = diagonal_mask(clr, params['weight'])
        table.loc[table.dist < mask, ['balanced.sum', 'balanced.avg']] = np.nan
    # the balanced values are missing below the larger of the two masks: that is the ignore_diags in effect, one value
    # in the parameter table (R4 11-19: ignore_diags 0 beside a masked 2 read as 0; cooltools dots then gives 137, not 127)
    effective = max(int(params['ignore_diags']), mask)
    stats = {'n_rows': len(table), 'settings': {'diagonal mask source': source},
             # with smoothing cooltools smooths before this mask, so the requested value is the one in effect there
             **({'effective_params': {'ignore_diags': effective}}
                if effective != params['ignore_diags'] and not params['smooth'] else {}),
             # cooltools expected_cis reads both only inside `if smooth`.
             **({'unused_params': {name: 'smooth=false: cooltools does not read it without smoothing'
                                   for name in ('aggregate_smoothed', 'smooth_sigma')}}
                if not params['smooth'] else {})}
    return table, mask, stats


def trans(clr, view, params, nproc):
    if view.chrom.nunique() < 2:
        raise ValueError(f'trans expected needs at least two chromosomes; the view has {sorted(set(view.chrom))}')
    table = cooltools.expected_trans(clr, view_df=view, clr_weight_name=params['weight'],
                                     chunksize=params['chunksize'], nproc=nproc)
    chrom = dict(zip(view.name, view.chrom))
    # cooltools pairs every two view regions, arms of one chromosome too; only different chromosomes are trans
    table = table.loc[[chrom[a] != chrom[b] for a, b in zip(table.region1, table.region2)]].reset_index(drop=True)
    stats = {'n_rows': len(table), 'n_valid': int(table['n_valid'].sum()),
             'trans_contacts': int(table['count.sum'].sum()),
             'unused_params': {name: 'trans blocks have no distance or diagonal; cooltools expected_trans does not read it' for name in CIS_ONLY}}
    # ignore_diags is the weight column's registered mask (what the balanced values were computed under), kept so
    # the expected_matches check compares it like a cis expected; it removes nothing here
    mask, source = diagonal_mask(clr, params['weight'])
    stats['settings'] = {'diagonal mask source': source}
    return table, mask, stats


def run(ctx, inputs, params):
    contact_type = params.get('contact_type', 'cis')
    if contact_type not in ('cis', 'trans'):
        raise ValueError(f"contact_type is cis or trans; got {contact_type!r}")
    obj = one(inputs, 'matrix')
    clr = cooler.Cooler(obj.uri)
    view = view_for(clr, ctx, obj, params, exclude_all_n_arms=params.get('exclude_all_n_arms', True))
    table, mask, stats = (cis if contact_type == 'cis' else trans)(clr, view, params, ctx.nproc)
    facts = dict(source_matrix=obj.object_id, sample=obj.facts['sample'], bin_size=int(clr.binsize),
                 weight_column=params['weight'], view=params['view'], ignore_diags=mask,
                 smoothed=bool(params['smooth']) if contact_type == 'cis' else False,
                 contact_type=contact_type, view_regions=view.values.tolist())
    facts['diagonal_mask_source'] = stats['settings']['diagonal mask source']
    return output('expected', write_table(ctx, 'expected.parquet', table, facts), facts=facts, stats=stats)

"""Each replicate's CustardPy insulation change from the caller's reference mean."""
import numpy as np
import pandas as pd
from ._common import COORDS, output, read_table, write_table
from .custard_insulation import METHOD

def deltas(values, reference_condition):
    if values.duplicated(COORDS+['sample']).any():
        raise ValueError('duplicate measurement for a sample and boundary')
    references = values.loc[values.condition.eq(reference_condition)]
    if references.empty:
        raise ValueError('reference condition has no measurements')
    refs = references.groupby(COORDS, sort=False).agg(reference_value=('value','mean'),
        reference_evaluable=('evaluable','all'), n_reference=('sample','nunique')).reset_index()
    out = values.merge(refs, on=COORDS, how='left', validate='many_to_one')
    out['evaluable'] &= out.reference_evaluable & np.isfinite(out.value) & np.isfinite(out.reference_value)
    out['delta'] = out.value - out.reference_value
    return out

def run(ctx, inputs, params):
    if any(o.facts.get('method') != METHOD for o in inputs['values']):
        raise ValueError('mixed or non-CustardPy insulation scales')
    frame = deltas(pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True),
                   params['reference_condition'])
    facts = dict(method=METHOD, reference_condition=params['reference_condition'],
                 reference_estimator='equal-weight mean of reference biological samples', parameters=params)
    where='result/boundary_multifactor_delta/'
    (ctx.staging/where).mkdir(parents=True, exist_ok=True)
    return output('deltas',write_table(ctx,where+'deltas.parquet',frame,facts,tsv=True),facts=facts,
                  stats={'n_rows':len(frame)})

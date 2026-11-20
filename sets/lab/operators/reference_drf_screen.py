"""Threshold selection from previously computed independent-sample intervals."""
import numpy as np
import pandas as pd
from ._common import COORDS, one, outputs, read_table, write_table

def run(ctx, inputs, params):
    obj=one(inputs,'intervals')
    intervals,meta=read_table(obj.path)
    if params['effect_threshold'] < 0:
        raise ValueError('effect_threshold must be nonnegative')
    baseline=params['reference_condition']
    reference=intervals.loc[intervals.condition.eq(baseline),COORDS+['n','mean','ci_low','ci_high','interval_status']]
    if not len(reference):
        raise ValueError('reference_condition has no independent intervals')
    if set(params['selection_conditions'])-set(intervals.condition):
        raise ValueError('selection_conditions contains a group without independent intervals')
    reference=reference.rename(columns={k:'reference_'+k for k in ['n','mean','ci_low','ci_high','interval_status']})
    result=intervals.merge(reference,on=COORDS,how='left',validate='many_to_one')
    result['reference_condition']=baseline
    result['difference']=result['mean']-result.reference_mean
    result['intervals_disjoint']=(result.interval_status.eq('estimable') & result.reference_interval_status.eq('estimable')
        & ((result.ci_low>result.reference_ci_high)|(result.ci_high<result.reference_ci_low)))
    result['effect_pass']=result['mean'].abs()>params['effect_threshold']
    eligible=result.condition.ne(baseline)
    if params['selection_conditions']:
        eligible &= result.condition.isin(params['selection_conditions'])
    result['selected']=eligible & result.intervals_disjoint & result.effect_pass
    result['direction']=np.select([result['mean']>0,result['mean']<0],['positive','negative'],default='zero')
    result.loc[result['mean'].isna(), 'direction'] = 'unavailable'
    result['effect_threshold']=params['effect_threshold']
    facts={**meta,**obj.facts,'reference_condition':baseline,'selection_conditions':params['selection_conditions'],
        'effect_threshold':params['effect_threshold'],'selection_rule':'strictly disjoint independent-sample t CIs against named group AND abs(group mean DRF)>threshold',
        'selection_is_independent_validation':False}
    membership=read_table(one(inputs,'membership').path)[0]
    selection_groups=set(params['selection_conditions'] or intervals.condition.tolist()) | {baseline}
    facts['selection_samples']=membership.loc[membership.interval_included & membership.condition.isin(selection_groups),'sample'].tolist()
    sources=facts.get('reading_sources',{})
    facts['selection_sources']=[sources[name] for name in facts['selection_samples'] if name in sources]
    dest='result/reference_drf_screen/'
    (ctx.staging/dest).mkdir(parents=True,exist_ok=True)
    path=write_table(ctx,dest+'bins.parquet',result,facts,tsv=True)
    return outputs({'bins':path},facts={'bins':facts},stats={'n_selected':int(result.selected.sum())})

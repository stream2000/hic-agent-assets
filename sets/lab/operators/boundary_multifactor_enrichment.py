"""Observed class annotation summaries against their already-computed random background."""
import numpy as np
import pandas as pd
from ._common import one, outputs, read_table, write_table
from .random_positions import baseline_row, BASELINE_COLUMNS

KEYS=['classification','feature_kind','feature_set','condition','flank_bp']

def compare(observed, random, epsilon):
    rows=[]
    for _,r in observed.iterrows():
        match=np.ones(len(random),bool)
        for k in KEYS:
            match &= random[k].eq(r[k]).to_numpy() if pd.notna(r[k]) else random[k].isna().to_numpy()
        values=random.loc[match,'fraction'].to_numpy(float)
        values=values[np.isfinite(values)]
        fraction=r['fraction']
        row=baseline_row(fraction,values,**{k:r[k] for k in KEYS},n=int(r.n_features),
            against='declared random background',universe=r.background_mode)
        row['p_two_sided']=min(1.,2*min(row['p_above_random'],row['p_below_random'])) if len(values) and np.isfinite(fraction) else np.nan
        row['source_min_tail_p']=(1+min((values>=fraction).sum(),(values<=fraction).sum()))/len(values) if len(values) and np.isfinite(fraction) else np.nan
        with np.errstate(divide='ignore',invalid='ignore'):
            row['source_log2_fold']=float(np.log2(fraction/row['random_mean']+epsilon)) if row['random_mean'] else np.nan
        if not len(values) or not np.isfinite(fraction):
            row['p_above_random']=row['p_below_random']=np.nan
        row['background_mode']=r.background_mode
        rows.append(row)
    return pd.DataFrame(rows,columns=KEYS+[c for c in BASELINE_COLUMNS if c not in KEYS]+['p_two_sided','source_min_tail_p','source_log2_fold','background_mode'])

def run(ctx,inputs,params):
    observed=one(inputs,'observed');random=one(inputs,'random')
    table=compare(read_table(observed.path)[0],read_table(random.path)[0],params['fold_epsilon'])
    facts=dict(parameters=params,observed=observed.object_id,random=random.object_id,
        random_test='North corrected empirical tails; capped doubled minimum; source notebook minimum tail separately')
    where='result/boundary_multifactor_enrichment/'
    (ctx.staging/where).mkdir(parents=True,exist_ok=True)
    path=write_table(ctx,where+'enrichment.parquet',table,facts,tsv=True)
    return outputs({'enrichment':path},facts={'enrichment':facts},stats={'n_enrichments':len(table)})

"""Observed class annotation summaries against their already-computed random background."""
import numpy as np
import pandas as pd
from ._common import one, outputs, read_table, write_table
from .random_positions import baseline_row, BASELINE_COLUMNS

KEYS=['classification','feature_kind','feature_set','condition','flank_bp']

def universe_text(r):
    """What the random draws were taken from, so two runs with different backgrounds do not read as one quantity:
    the mode, the pool and its size (a gene_subset draws DE-sized gene sets from the tested genes; a boundary_subset
    draws class-sized boundary sets from the boundary universe)."""
    pool,n=r.get('background_pool'),r.get('n_background_pool')
    if pool is None or pd.isna(n): return r.background_mode
    return f"{r.background_mode}: {int(n)} {pool}"

NULLS=('gene_subset','boundary_subset')
SIDE_BY_SIDE=[f'{c}_{n}' for n in NULLS for c in ('fold','p_two_sided','q_bh')]

def two_sided(row, n_values):
    return min(1.,2*min(row['p_above_random'],row['p_below_random'])) if n_values and np.isfinite(row['observed']) else np.nan

def bh(p):
    """Benjamini-Hochberg adjusted p-values of the finite entries of a Series (the others stay NaN)."""
    q=pd.Series(np.nan,index=p.index)
    ok=p.dropna()
    if ok.empty: return q
    order=ok.sort_values(kind='mergesort')
    adj=(order*len(order)/np.arange(1,len(order)+1))[::-1].cummin()[::-1].clip(upper=1.)
    q.loc[adj.index]=adj
    return q

def matching(random, r, null=None):
    """The draws of one observed row: its keys and, when the random table says which null a draw came from, that null
    (the row's own mode, or the named one)."""
    match=np.ones(len(random),bool)
    for k in KEYS:
        match &= random[k].eq(r[k]).to_numpy() if pd.notna(r[k]) else random[k].isna().to_numpy()
    if 'background_mode' in random:
        match &= random['background_mode'].eq(null or r.background_mode).to_numpy()
    values=random.loc[match,'fraction'].to_numpy(float)
    return values[np.isfinite(values)]

def compare(observed, random, epsilon):
    """One row per observed row, against the draws of its own mode (background_mode: the null the main columns report).
    Rows of DE sets also carry the fold and the two-sided p against each of the two nulls (gene_subset, boundary_subset)
    side by side, empty where that null was not drawn (no tested genes); the mode only names which of the two the main
    columns read. p_floor is the smallest two-sided p the number of draws can give, 2 / (draws + 1); q_bh is the
    Benjamini-Hochberg adjusted two-sided p over each (classification, feature_kind) family of rows."""
    rows=[]
    for _,r in observed.iterrows():
        values=matching(random,r)
        fraction=r['fraction']
        row=baseline_row(fraction,values,**{k:r[k] for k in KEYS},n=int(r.n_features),
            against='declared random background',universe=universe_text(r))
        row['p_two_sided']=two_sided(row,len(values))
        row['p_floor']=min(1.,2/(len(values)+1)) if len(values) and np.isfinite(fraction) else np.nan
        row['source_min_tail_p']=(1+min((values>=fraction).sum(),(values<=fraction).sum()))/len(values) if len(values) and np.isfinite(fraction) else np.nan
        with np.errstate(divide='ignore',invalid='ignore'):
            row['source_log2_fold']=float(np.log2(fraction/row['random_mean']+epsilon)) if row['random_mean'] else np.nan
        if not len(values) or not np.isfinite(fraction):
            row['p_above_random']=row['p_below_random']=np.nan
        row['background_mode']=r.background_mode
        row['n_background_pool']=r.get('n_background_pool',np.nan)
        for null in NULLS:
            other=matching(random,r,null) if r['feature_kind']=='de' else []
            both=baseline_row(fraction,other,**{k:r[k] for k in KEYS}) if len(other) else {}
            row[f'fold_{null}']=both.get('fold_over_random',np.nan)
            row[f'p_two_sided_{null}']=two_sided(dict(both,observed=fraction),len(other)) if len(other) else np.nan
        rows.append(row)
    table=pd.DataFrame(rows,columns=KEYS+[c for c in BASELINE_COLUMNS if c not in KEYS]+['p_two_sided','p_floor','source_min_tail_p','source_log2_fold','background_mode','n_background_pool']
                       +[c for c in SIDE_BY_SIDE if not c.startswith('q_bh')])
    family=table.groupby(['classification','feature_kind'],sort=False,dropna=False)
    table['q_bh']=family['p_two_sided'].transform(bh)
    for null in NULLS:
        table[f'q_bh_{null}']=family[f'p_two_sided_{null}'].transform(bh)
    return table[KEYS+[c for c in BASELINE_COLUMNS if c not in KEYS]+['p_two_sided','p_floor','q_bh','source_min_tail_p','source_log2_fold','background_mode','n_background_pool']+SIDE_BY_SIDE]

def run(ctx,inputs,params):
    observed=one(inputs,'observed');random=one(inputs,'random')
    table=compare(read_table(observed.path)[0],read_table(random.path)[0],params['fold_epsilon'])
    facts=dict(parameters=params,observed=observed.object_id,random=random.object_id,
        random_test='North corrected empirical tails; capped doubled minimum; source notebook minimum tail separately; '
                    'q_bh = Benjamini-Hochberg over each (classification, feature_kind) family; p_floor = 2 / (draws + 1)')
    where='result/boundary_multifactor_enrichment/'
    (ctx.staging/where).mkdir(parents=True,exist_ok=True)
    path=write_table(ctx,where+'enrichment.parquet',table,facts,tsv=True)
    return outputs({'enrichment':path},facts={'enrichment':facts},stats={'n_enrichments':len(table)})

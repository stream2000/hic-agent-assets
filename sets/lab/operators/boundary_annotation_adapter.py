"""Join already-computed DE estimates to declared gene loci by stable IDs; no RNA-seq inference.
Loci keep the annotation intervals; the annotation step sets interval or TSS geometry (de_gene_geometry)."""
import numpy as np
import pandas as pd
from ._common import gene_id_namespace, one, output, read_table, write_table

def annotation_frame(obj):
    frame = read_table(obj.path)[0]
    side = obj.path.parent / 'annotations.parquet'
    if side.exists():
        extra = pd.read_parquet(side)
        if len(extra) != len(frame): raise ValueError('annotation coordinates and metadata rows differ')
        frame = pd.concat([frame.reset_index(drop=True),extra.drop(columns=[c for c in extra if c in frame]).reset_index(drop=True)],axis=1)
    return frame

def adapt(annotations, processed, params):
    if params['direction'] not in ('both','up','down') or params['unmatched_ids'] not in ('error','drop'):
        raise ValueError('unknown processed-DE direction or unmatched-ID policy')
    a=annotations.copy();d=processed.rename(columns={v:k for k,v in params['columns'].items()}).copy()
    if not {'gene_id','effect','adjusted_p'} <= set(d):
        raise ValueError('processed DE needs mapped gene_id, effect and adjusted_p columns')
    if 'gene_id' not in a: raise ValueError('annotation needs gene_id, not gene symbols inferred from coordinates')
    def ids(x):
        x=x.astype(str)
        return x.str.replace(r'\.\d+$','',regex=True) if params['strip_id_version'] else x
    a['gene_id']=ids(a.gene_id);d['gene_id']=ids(d.gene_id)
    if d.gene_id.duplicated().any(): raise ValueError('multiple DE rows for a normalized gene ID')
    unmatched=sorted(set(d.gene_id)-set(a.gene_id))
    if unmatched and params['unmatched_ids']=='error':
        raise ValueError('DE IDs absent from annotation: '+', '.join(unmatched[:10]))
    merged=a.merge(d[['gene_id','effect','adjusted_p']],on='gene_id',validate='many_to_one')
    keep=np.isfinite(merged.adjusted_p)&(merged.adjusted_p <= params['adjusted_p_max'])
    keep &= merged.effect.abs() >= params['effect_min']
    if params['direction']=='up': keep &= merged.effect > 0
    if params['direction']=='down': keep &= merged.effect < 0
    return merged.loc[keep].drop_duplicates(['gene_id','chrom','start','end']).reset_index(drop=True),unmatched

def run(ctx,inputs,params):
    # The ordered annotation list has one coordinate source: the first set.
    # Other sets remain inputs of the independent annotation/enrichment branch.
    a,d=inputs['annotation'][0],one(inputs,'processed')
    namespace,inferred=gene_id_namespace([a,d],params['gene_id_namespace'])
    params=dict(params,gene_id_namespace=namespace)
    for obj in (a,d):
        if obj.facts.get('gene_id_namespace') != namespace:
            raise ValueError(f'gene_id_namespace must be declared and match on annotation and processed DE '
                             f'({namespace}): {obj.object_id} declares {obj.facts.get("gene_id_namespace")}')
    if a.facts.get('coordinate_system') not in ('BED0','0-based half-open'):
        raise ValueError('annotation coordinate_system must declare BED0')
    frame,unmatched=adapt(annotation_frame(a),read_table(d.path)[0],params)
    facts=dict(a.facts,condition=d.facts.get('condition'),source=d.facts.get('source','processed_DE'),
        adapter_parameters=params,unmatched_gene_ids=unmatched,
        processed_input=d.object_id,annotation_input=a.object_id,
        coordinate_annotation_source=a.facts.get('source'),
        other_annotation_inputs=[o.object_id for o in inputs['annotation'][1:]])
    return output('genes',write_table(ctx,'de_genes.parquet',frame,facts),facts=facts,
        stats={'n_genes':frame.gene_id.nunique(),'n_unmatched_ids':len(unmatched),
               **({'effective_params':{'gene_id_namespace':namespace}} if inferred else {})})

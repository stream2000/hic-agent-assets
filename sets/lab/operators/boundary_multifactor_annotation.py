"""Class-specific distinct-feature annotation and declared-background permutation enrichment."""
import numpy as np
import pandas as pd
from scipy import sparse
from ._common import COORDS, match_chromosomes, gene_id_namespace, one, outputs, read_table, write_table
from .interval_relations import relation_pairs
from .random_positions import baseline_row
from .boundary_annotation_adapter import annotation_frame

ANNOTATION_COLUMNS=['classification','feature_kind','feature_set','condition','feature_id','distance_bp',
                    'has_overlap','flank_bp']
SUMMARY_COLUMNS=['classification','feature_kind','feature_set','condition','flank_bp','n_boundaries',
                 'n_features','n_with_overlap','fraction','median_distance_bp','background_mode','background_pool',
                 'n_background_pool']

def tss_frame(frame):
    """Strand-aware one-base BED0 TSS of each gene row (+: start, -: end-1); a one-base TSS maps to itself."""
    if 'strand' not in frame or not frame.strand.isin(['+','-']).all():
        raise ValueError('de_gene_geometry=tss needs a + or - strand on every DE and tested gene row; '
                         'give gene sets with a strand column, or use de_gene_geometry=interval')
    start=np.where(frame.strand.eq('+'),frame.start,frame.end-1)
    return frame.assign(start=start,end=start+1)

def feature_geometry(frame, kind):
    """Loop anchors share a loop ID; multiple gene loci share a stable gene ID."""
    if kind=='loop':
        ids=(frame.chrom1.astype(str)+':'+frame.start1.astype(str)+'-'+frame.end1.astype(str)+'|'+frame.chrom2.astype(str)+':'+frame.start2.astype(str)+'-'+frame.end2.astype(str))
        pieces=[]
        for side in (1,2):
            cols=[f'chrom{side}',f'start{side}',f'end{side}']
            part=frame[cols].copy();part.columns=COORDS
            pieces.append(part.assign(feature_id=ids))
        return pd.concat(pieces,ignore_index=True)
    if kind in ('gene','de'):
        if 'gene_id' not in frame: raise ValueError('gene annotation requires stable gene_id')
        return frame[COORDS].assign(feature_id=frame.gene_id.astype(str))
    return frame[COORDS].assign(feature_id=frame.chrom.astype(str)+':'+frame.start.astype(str)+'-'+frame.end.astype(str))

def incidence(boundaries, geometry, flank):
    """Background-boundary x unique-feature incidence, half-open overlaps; loops counted once.
    relation_pairs returns index labels, so rows are renumbered by position first (a class subset keeps
    its original labels; custard pilot 11-16, two chromosomes)."""
    boundaries=boundaries.reset_index(drop=True);geometry=geometry.reset_index(drop=True)
    ids=list(dict.fromkeys(geometry.feature_id));index={x:i for i,x in enumerate(ids)}
    query=boundaries[COORDS].assign(start=np.maximum(boundaries.start-flank,0),end=boundaries.end+flank)
    rows,cols=[],[]
    for i,j,_,_ in relation_pairs(query,geometry[COORDS],'overlap',0,1):
        if j is not None: rows.append(i);cols.append(index[geometry.feature_id.iloc[int(j)]])
    mat=sparse.csr_matrix((np.ones(len(rows),bool),(rows,cols)),shape=(len(boundaries),len(ids)))
    return mat,ids

def nearest_distances(boundaries, geometry):
    boundaries=boundaries.reset_index(drop=True);geometry=geometry.reset_index(drop=True)
    ids=list(dict.fromkeys(geometry.feature_id));dist={x:np.inf for x in ids}
    if len(boundaries):
        for i,j,_,d in relation_pairs(geometry[COORDS],boundaries[COORDS],'nearest',0,1):
            if j is not None:
                fid=geometry.feature_id.iloc[i];dist[fid]=min(dist[fid],d)
    return {k:v if np.isfinite(v) else np.nan for k,v in dist.items()}

def flanks_of(kind, params):
    """The boundary extensions a feature kind is read at: genes and DE genes at every gene_flanks_bp, peaks at
    peak_flank_bp, loop anchors at loop_anchor_flank_bp (the authors' three scripts use three rules)."""
    if kind in ('gene','de'):
        return params['gene_flanks_bp']
    return [params['peak_flank_bp'] if kind=='peak' else params['loop_anchor_flank_bp']]

def hit_ids(mat, rows):
    return np.unique(mat[rows].indices)

NULLS = ('gene_subset', 'boundary_subset')
DRAW_KIND = {'boundary_subset': 0, 'gene_subset': 1}


def stream(params, class_i, feature_i, null):
    """One generator per (class, feature set at one flank, null): a draw of one never moves the picks of another, so a
    run that changes de_background_mode leaves every peak, loop and gene row byte-identical (Q07 r1/r2: one shared
    stream made every class after the first DE row draw different boundaries)."""
    return np.random.default_rng([int(params['random_seed']), class_i, feature_i, DRAW_KIND[null]])


def gene_pool(own, set_name, ids, geometry, gene_background, flank, chosen):
    """(tested-gene incidence of the class boundaries, tested gene IDs) of the gene_subset null; the errors name the
    DE set and the fixes. When gene_subset is not the chosen mode the second null is a bonus: nothing in it may stop a
    run that asked for boundary_subset, so the caller reads a ValueError there as 'no gene null'."""
    fix = '; or set de_background_mode=boundary_subset to draw boundaries instead of tested genes'
    if gene_background is None:
        raise ValueError(f'DE set {set_name}: de_background_mode=gene_subset draws from the tested-gene '
            'universe, but none is given; pass tested_gene_sets=[<every gene tested in the DE analysis>]'+fix)
    tested,test_ids=incidence(own,gene_background,flank)
    missing=sorted(set(ids)-set(test_ids))
    if missing:
        raise ValueError(f'DE set {set_name}: {len(missing)} of {len(ids)} DE gene IDs are not in the tested '
            f'genes (e.g. {", ".join(missing[:5])}); the tested set must contain every DE gene, in the same '
            'gene_id_namespace and annotation'+fix)
    loci=set(gene_background[COORDS+['feature_id']].itertuples(index=False,name=None))
    off=set(geometry[COORDS+['feature_id']].itertuples(index=False,name=None))-loci
    if off:
        raise ValueError(f'DE set {set_name}: {len(off)} DE loci have no tested-gene locus with the same ID '
            f'and coordinates (e.g. {sorted(off)[:3]}); DE and tested genes must come from the same gene '
            'annotation, and de_gene_geometry converts both to the same interval or TSS geometry'+fix)
    return tested,test_ids


def analyse(positions, features, background, params, mode):
    accepted=positions.loc[positions.accepted].reset_index(drop=True)
    universe=background[COORDS].drop_duplicates().reset_index(drop=True) if background is not None else accepted[COORDS]
    if universe.duplicated(COORDS).any(): raise ValueError('background intervals must be distinct')
    # Membership is geometric, so IDs and input row order are never join keys.
    mapped=accepted.merge(universe.assign(background_row=np.arange(len(universe))),on=COORDS,
                           how='left',validate='many_to_one')
    if mapped.background_row.isna().any():
        raise ValueError('all accepted boundaries must occur in the declared boundary background')
    annotations,summary,draw_rows=[],[],[]
    expanded=[(*f,d) for f in features for d in flanks_of(f[0],params)]
    # a feature's stream is named by its place in the sorted (kind, set, condition, flank) order, not by its position in
    # the input list: the same sets given in another order (two runs of one question list them differently) draw the same
    rank={i:r for r,i in enumerate(sorted(range(len(expanded)),key=lambda i:(expanded[i][0],expanded[i][1],str(expanded[i][2]),expanded[i][5])))}
    chosen_null=params['de_background_mode']
    for class_i,label in enumerate(params['class_labels'] or list(dict.fromkeys(accepted.classification))):
        own=mapped.loc[mapped.classification.eq(label)]
        selected=own.background_row.to_numpy(int)
        for feature_i,(kind,set_name,condition,geometry,gene_background,flank) in enumerate(expanded):
            mat,ids=incidence(universe,geometry,flank)
            observed_ids=hit_ids(mat,selected)
            distances=nearest_distances(own,geometry) if mode=='observed' else {}
            background_mode=chosen_null if kind=='de' else 'boundary_subset'
            pool,n_pool=('accepted reference boundaries' if background is None else 'declared boundary background'),len(universe)
            chances={}    # null -> the fraction of each draw
            if mode=='random':
                rng=stream(params,class_i,rank[feature_i],'boundary_subset')
                picks=(rng.choice(len(universe),len(selected),replace=False) for _ in range(params['random_draws']))
                chances['boundary_subset']=[len(hit_ids(mat,p))/len(ids) if ids else np.nan for p in picks]
            if kind=='de' and (mode=='random' or chosen_null=='gene_subset'):
                # the gene null is the authors' (permute_boundary_DEG.sh) and the boundary null the S5b-style one: they
                # answer different questions, so both are drawn and both are delivered; de_background_mode names the
                # one the row's own columns (and the summary's pool) report
                try:
                    tested,test_ids=gene_pool(own,set_name,ids,geometry,gene_background,flank,chosen_null)
                except ValueError:
                    if chosen_null=='gene_subset': raise
                    tested=None
                if tested is not None:
                    if mode=='random':
                        tested_hits=set(hit_ids(tested,np.arange(len(own))))
                        rng=stream(params,class_i,rank[feature_i],'gene_subset')
                        chances['gene_subset']=[len(set(rng.choice(len(test_ids),len(ids),replace=False))&tested_hits)/len(ids)
                                                if ids else np.nan for _ in range(params['random_draws'])]
                    if chosen_null=='gene_subset':
                        pool,n_pool='tested genes (distinct gene IDs)',len(test_ids)
            fraction=len(observed_ids)/len(ids) if ids else np.nan
            common=dict(classification=label,feature_kind=kind,feature_set=set_name,condition=condition,flank_bp=flank)
            hits=set(observed_ids)
            for i,fid in enumerate(ids) if mode=='observed' else []:
                annotations.append(dict(common,feature_id=fid,distance_bp=distances[fid],has_overlap=i in hits))
            finite=np.asarray(list(distances.values()),float);finite=finite[np.isfinite(finite)]
            summary.append(dict(common,n_boundaries=len(own),n_features=len(ids),n_with_overlap=len(hits),
                fraction=fraction,median_distance_bp=float(np.median(finite)) if len(finite) else np.nan,
                background_mode=background_mode,background_pool=pool,n_background_pool=n_pool))
            for null,chance in chances.items():
                for i,x in enumerate(chance): draw_rows.append(dict(common,draw=i,fraction=x,background_mode=null))
    return {'annotations':pd.DataFrame(annotations,columns=ANNOTATION_COLUMNS),
        'summary':pd.DataFrame(summary,columns=SUMMARY_COLUMNS),
        'random':pd.DataFrame(draw_rows,columns=['classification','feature_kind','feature_set','condition','flank_bp','draw','fraction','background_mode'])}

def run_mode(ctx,inputs,params,mode):
    positions = one(inputs, 'positions')
    position_frame = read_table(positions.path)[0]
    if params['de_background_mode'] not in ('gene_subset','boundary_subset'):
        raise ValueError('unknown DE random background mode')
    if not params['gene_flanks_bp'] or any(d < 0 for d in params['gene_flanks_bp']) or params['peak_flank_bp'] < 0 \
            or params['loop_anchor_flank_bp'] < 0:
        raise ValueError('annotation flanks must be nonnegative and gene_flanks_bp nonempty')
    if mode=='random' and params['random_draws'] < 1:
        raise ValueError('random_draws must be positive')
    tested=inputs.get('tested') or []
    gene_objs=[o for k in ('genes','degs','tested') for o in inputs.get(k) or []]
    inferred=False
    if gene_objs:
        namespace,inferred=gene_id_namespace(gene_objs,params['gene_id_namespace'])
        params=dict(params,gene_id_namespace=namespace)
    if params['de_gene_geometry'] not in ('interval','tss'): raise ValueError('de_gene_geometry is interval or tss')
    # One geometry for DE genes and the tested universe they are drawn against; full gene annotations stay intervals.
    def de_rows(frame): return tss_frame(frame) if params['de_gene_geometry']=='tss' else frame
    tested_frame = (match_chromosomes(position_frame, feature_geometry(de_rows(annotation_frame(tested[0])), 'gene'),
                                     positions, tested[0]) if tested else None)
    features=[]
    for kind,slot in [('peak','peaks'),('loop','loops'),('gene','genes'),('de','degs')]:
        for obj in inputs.get(slot) or []:
            if kind in ('gene','de') and (obj.facts.get('coordinate_system') not in ('BED0','0-based half-open') or
                    obj.facts.get('gene_id_namespace')!=params['gene_id_namespace']):
                raise ValueError(f"genes must declare BED0 coordinates and the requested gene_id_namespace "
                                 f"({params['gene_id_namespace']}): {obj.object_id} declares coordinate_system="
                                 f"{obj.facts.get('coordinate_system')}, gene_id_namespace={obj.facts.get('gene_id_namespace')}")
            if kind=='de' and tested and tested[0].facts.get('gene_id_namespace')!=obj.facts.get('gene_id_namespace'):
                raise ValueError(f"DE and tested genes must share their ID namespace: {obj.object_id} declares "
                                 f"{obj.facts.get('gene_id_namespace')}, tested {tested[0].object_id} declares "
                                 f"{tested[0].facts.get('gene_id_namespace')}")
            frame = annotation_frame(obj)
            geometry = feature_geometry(de_rows(frame) if kind == 'de' else frame, kind)
            geometry = match_chromosomes(position_frame, geometry, positions, obj)
            features.append((kind, str(obj.facts.get('source') or obj.facts.get('sample') or slot),
                             obj.facts.get('condition'), geometry, tested_frame if kind == 'de' else None))
    background = None
    if inputs.get('background'):
        obj = one(inputs, 'background')
        background = match_chromosomes(position_frame, read_table(obj.path)[0], positions, obj)
    tables = analyse(position_frame, features, background, params, mode)
    facts=dict(parameters=params,background_source='accepted reference boundaries' if background is None else inputs['background'][0].object_id,
        geometry='BED0 half-open; overlap union, distinct loops and gene IDs; interval gap nearest distance; DE and tested '
                 'genes '+('strand-aware one-base TSS' if params['de_gene_geometry']=='tss' else 'annotation intervals'),
        random_test='North corrected empirical tails and capped doubled minimum; source notebook min-tail separately')
    tables={k:v for k,v in tables.items() if k in (['annotations','summary'] if mode=='observed' else ['random'])}
    where='result/boundary_multifactor_' + ('annotation' if mode=='observed' else 'background') + '/'
    (ctx.staging/where).mkdir(parents=True,exist_ok=True)
    files={k:write_table(ctx,where+k+'.parquet',v,facts,tsv=True) for k,v in tables.items()}
    return outputs(files,facts={k:facts for k in files},stats={'n_rows':sum(len(t) for t in tables.values()),
        **({'effective_params':{'gene_id_namespace':params['gene_id_namespace']}} if inferred else {})})


def run(ctx,inputs,params):
    return run_mode(ctx,inputs,params,'observed')

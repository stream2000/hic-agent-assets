"""Ordered configurable factor rules over condition or biological-sample votes."""
import json
import numpy as np
import pandas as pd
from ._common import COORDS, one, outputs, read_table, write_table
from .custard_insulation import METHOD

OPS = {'gt':np.greater, 'ge':np.greater_equal, 'lt':np.less, 'le':np.less_equal}

# classification_mode=paper: the ordered classes of Nakato 2023 (Fig. 5d), as classify_boundaries.py annotate_boundary writes them,
# over three roles the caller names conditions for (factor_groups): loader, cohesin, architectural. One comparison per role:
# that map's delta from the reference against delta_threshold, strictly above it for a loss, at or below minus it for a gain.
PAPER_ROLES = ('loader', 'cohesin', 'architectural')

def paper_rules():
    def p(role, op, negative=False): return dict(factor=role, op=op, negative=negative)
    return [dict(label='All-dependent', when={'all':[p('loader','gt'), p('architectural','gt')]}),
        dict(label='Cohesin-dependent', when={'any':[p('loader','gt'), p('cohesin','gt')]}),
        dict(label='Cohesinsep-CTCFlost', when={'all':[p('architectural','gt'), p('cohesin','le',True), p('loader','le',True)]}),
        dict(label='CTCF-dependent', when=p('architectural','gt')),
        dict(label='CTCF-separated', when=p('architectural','le',True)),
        dict(label='Cohesin-separated', when={'any':[p('cohesin','le',True), p('loader','le',True)]}),
        dict(label='Robust', when={'not':{'any':[p(r,'gt') for r in ('loader','cohesin','architectural')]}})]

def effective(params, frame=None):
    """The parameters the classification runs with: replicate_vote as given; paper mode with its fixed ordered rules and
    one-map votes, after checking that each role is one condition of one registered map."""
    mode = params.get('classification_mode', 'replicate_vote')
    if mode not in ('paper', 'replicate_vote'):
        raise ValueError(f'classification_mode is paper or replicate_vote, not {mode!r}')
    if mode == 'replicate_vote':
        return dict(params, classification_mode=mode)
    factors = params['factor_groups']
    if set(factors) != set(PAPER_ROLES) or any(len(v) != 1 for v in factors.values()):
        raise ValueError(f'classification_mode=paper compares one map per factor with the reference: factor_groups must be '
                         f'exactly {{{", ".join(PAPER_ROLES)}}}, each naming one condition (got {dict(factors)}); for several '
                         'maps per factor and a vote over them use classification_mode=replicate_vote')
    if params.get('class_rules'):
        raise ValueError('classification_mode=paper fixes the ordered classes; class_rules was also given: leave it empty, '
                         'or use classification_mode=replicate_vote for your own rules')
    if frame is not None:
        for role, (condition,) in factors.items():
            n = frame.loc[frame.condition.eq(condition), 'sample'].nunique()
            if n != 1:
                raise ValueError(f'classification_mode=paper takes one registered map per factor; condition {condition} ({role}) '
                                 f'has {n}: register the merged map as one sample, or use classification_mode=replicate_vote')
    return dict(params, class_rules=paper_rules(), vote_unit='condition', classification_mode=mode)

def classify(frame, params):
    factors, rules = params['factor_groups'], params['class_rules']
    if params['vote_unit'] not in ('sample','condition') or params['nonboundary_priority'] not in ('before_rules','after_rules'):
        raise ValueError('unknown vote unit or nonboundary priority')
    if not factors or not rules or not 0 < params['majority_proportion'] <= 1:
        raise ValueError('factor_groups, ordered class_rules and a majority proportion in (0,1] are required')
    if any(not v for v in factors.values()):
        raise ValueError('factor groups cannot be empty')
    available=set(frame.condition)
    if any(set(v)-available for v in factors.values()):
        raise ValueError('factor group names a condition with no measured sample')
    labels=[r['label'] for r in rules]
    if len(labels)!=len(set(labels)):
        raise ValueError('class labels must be unique')
    decisions, evidence = [], []
    for coords, part in frame.groupby(COORDS, sort=False):
        mean=float(part.value.mean())
        valid=bool(part.evaluable.all())
        accepted=valid and mean > params['mean_score_min']
        ref=float(part.reference_value.iloc[0])
        assigned=params['unmatched_label'] if accepted else params['filtered_label']
        chosen=''
        def evaluate(node, path, rule):
            if 'all' in node or 'any' in node:
                key='all' if 'all' in node else 'any'
                if not node[key]: raise ValueError('rule logical groups cannot be empty')
                vals=[evaluate(x,path+'.'+str(i),rule) for i,x in enumerate(node[key])]
                return all(vals) if key=='all' else any(vals)
            if 'not' in node: return not evaluate(node['not'],path+'.not',rule)
            factor=node['factor']
            if factor not in factors or node['op'] not in OPS:
                raise ValueError('rule has unknown factor or comparison operation')
            votes=part.loc[part.condition.isin(factors[factor])]
            if params['vote_unit']=='condition':
                votes=votes.groupby('condition',sort=False).agg(delta=('delta','mean'),
                    value=('value','mean'),evaluable=('evaluable','all')).reset_index()
            column=node.get('quantity','delta')
            if column not in ('value','delta'): raise ValueError('rule quantity is value or delta')
            cutoff=float(node.get('threshold',params['delta_threshold']))
            if node.get('negative',False): cutoff=-cutoff
            n=len(votes); n_valid=int(votes.evaluable.sum())
            passed=int((OPS[node['op']](votes[column],cutoff)&votes.evaluable).sum())
            fraction=passed/n if n else np.nan
            match=bool(n and n_valid==n and (fraction >= params['majority_proportion']
                if params['majority_inclusive'] else fraction > params['majority_proportion']))
            evidence.append(dict(zip(COORDS,coords),rule=rule,predicate=path,factor=factor,
                quantity=column,operation=node['op'],threshold=cutoff,n_votes=n,n_valid=n_valid,
                n_passed=passed,passed_fraction=fraction,majority_proportion=params['majority_proportion'],
                majority_inclusive=params['majority_inclusive'],matched=match,
                conditions=json.dumps(factors[factor]),vote_unit=params['vote_unit']))
            return match
        nonboundary=accepted and ref >= params['nonboundary_threshold']
        for rule in rules:
            hit=evaluate(rule['when'],'0',rule['label'])
            if accepted and not chosen and hit:
                assigned=rule['label'];chosen=rule['label']
        if nonboundary and (params['nonboundary_priority']=='before_rules' or not chosen):
            assigned=params['nonboundary_label'];chosen='reference_score'
        decisions.append(dict(zip(COORDS,coords),value_mean=mean,reference_value=ref,
            evaluable=valid,accepted=accepted,classification=assigned,selected_rule=chosen,
            mean_score_min=params['mean_score_min'],nonboundary_threshold=params['nonboundary_threshold']))
    return pd.DataFrame(decisions,columns=COORDS+['value_mean','reference_value','evaluable','accepted',
        'classification','selected_rule','mean_score_min','nonboundary_threshold']),pd.DataFrame(evidence,columns=COORDS+['rule','predicate','factor','quantity','operation','threshold','n_votes','n_valid','n_passed','passed_fraction','majority_proportion','majority_inclusive','matched','conditions','vote_unit'])

def summarize(positions, params):
    """One row per label in a fixed order, zero counts included: every rule label (rule order), the reference-score
    label, the no-rule-matched label, the filtered label. assigned_by says how a row's boundaries got their label."""
    rows=[(r['label'],True,'rule') for r in params['class_rules']]+[
        (params['nonboundary_label'],True,'reference_score'),(params['unmatched_label'],True,'no_rule_matched'),
        (params['filtered_label'],False,'filter')]
    counts=positions.groupby(['classification','accepted']).size()
    summary=pd.DataFrame([dict(classification=label,accepted=accepted,assigned_by=how,
        n_boundaries=int(counts.get((label,accepted),0))) for label,accepted,how in rows])
    summary['fraction_all']=summary.n_boundaries/len(positions) if len(positions) else np.nan
    return summary

SCORE_UNIT='natural log1p(crossing mean / chromosome mean), CustardPy calceach'

def score_table(frame, positions, reference_condition):
    """One row per boundary: the score of every map (one column per sample), its delta from the reference
    (<sample>_delta, reference excluded), the mean score over all maps, whether it passed the filter, the class; the
    window and the unit ride on every row."""
    keyed=frame.set_index(COORDS+['sample'])
    samples=list(dict.fromkeys(frame['sample']))
    wide=keyed['value'].unstack('sample')[samples]
    others=list(dict.fromkeys(frame.loc[~frame.condition.eq(reference_condition),'sample']))
    delta=keyed['delta'].unstack('sample')[others].add_suffix('_delta')
    out=wide.join(delta).reset_index()
    out=out.merge(positions[COORDS+['value_mean','accepted','classification']].rename(columns={'value_mean':'mean_score'}),
                  on=COORDS,how='left',validate='one_to_one')
    window=frame['window_bp'].iloc[0] if 'window_bp' in frame and len(frame) else np.nan
    return out.assign(window_bp=window,score_unit=SCORE_UNIT)

def run(ctx,inputs,params):
    obj=one(inputs,'deltas')
    if obj.facts.get('method')!=METHOD: raise ValueError('classifier requires CustardPy insulation deltas')
    frame=read_table(obj.path)[0]
    params=effective(params,frame)
    positions,evidence=classify(frame,params)
    summary=summarize(positions,params)
    facts=dict(obj.facts,parameters=params,rule_semantics='ordered first matched; all predicates exported')
    tables={'positions':positions,'evidence':evidence,'summary':summary,
            'scores':score_table(frame,positions,obj.facts['reference_condition'])}
    where='result/boundary_multifactor_classify/'
    (ctx.staging/where).mkdir(parents=True,exist_ok=True)
    files={k:write_table(ctx,where+k+'.parquet',v,facts,tsv=True) for k,v in tables.items()}
    return outputs(files,facts={k:facts for k in files},stats={'n_positions':len(positions),
        'n_accepted':int(positions.accepted.sum()),'n_predicates':len(evidence)})

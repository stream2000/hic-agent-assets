"""Groupwise independent-sample t intervals; no selection threshold."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from ._common import COORDS, outputs, read_table, write_table
from .reference_drf import METRIC

def interval(values, confidence):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    n = len(values)
    mean = float(values.mean()) if n else np.nan
    if n < 2:
        return n, mean, np.nan, np.nan, 'unestimable'
    radius = float(t.ppf((1+confidence)/2, n-1) * values.std(ddof=1) / np.sqrt(n))
    return n, mean, mean-radius, mean+radius, 'estimable'


def independent_readings(objects, interval_samples, independent_units):
    frames, membership, used = [], [], set()
    seen_samples = set()
    for obj in objects:
        table, meta = read_table(obj.path)
        sample = obj.facts['sample']
        if sample in seen_samples:
            raise ValueError(f'sample {sample} supplied more than once; cannot count twice in interval n')
        seen_samples.add(sample)
        members = obj.facts.get('members') or meta.get('members') or []
        sources = obj.facts.get('source_samples') or meta.get('source_samples') or []
        pooled = bool(obj.facts.get('pooled') or meta.get('pooled') or len(members) > 1 or len(sources) > 1)
        derived = bool(members and members != [sample]) or bool(sources and sources != [sample])
        declared_independent = (sample in interval_samples or sample in independent_units
            or obj.facts.get('biological_replicate_status') in ('independent', 'verified'))
        reason = ('pooled_or_derived' if pooled or derived else
            'not_selected' if interval_samples and sample not in interval_samples else
            'independence_not_declared' if not declared_independent else '')
        unit = str(independent_units.get(sample, sample))
        if not reason and unit in used:
            raise ValueError(f'independent unit {unit} supplied twice; exclude a duplicate or pool')
        if not reason:
            used.add(unit)
            frame = table.loc[table.metric.eq(METRIC)].copy()
            if frame.duplicated(COORDS).any():
                raise ValueError(f'{sample} has repeated genomic bins')
            frame['condition'] = obj.facts['condition']
            frames.append(frame)
        membership.append(dict(sample=sample, condition=obj.facts['condition'], independent_unit=unit,
            interval_included=not bool(reason), exclusion_reason=reason, members=json.dumps(members),
            source_samples=json.dumps(sources)))
    if interval_samples and set(interval_samples)-seen_samples:
        raise ValueError('interval_samples contains samples without DRF readings')
    if not frames:
        raise ValueError('no independent sample readings remain: declare interval_samples or independent_units; pooled samples never count')
    return pd.concat(frames, ignore_index=True), pd.DataFrame(membership)


def run(ctx, inputs, params):
    if not 0 < params['confidence'] < 1:
        raise ValueError('confidence must be strictly between zero and one')
    values, membership = independent_readings(inputs['values'], params['interval_samples'], params['independent_units'])
    rows = []
    for key, part in values.groupby(COORDS+['condition'], observed=True, sort=True):
        n, mean, low, high, status = interval(part.loc[part.evaluable, 'value'], params['confidence'])
        rows.append(dict(zip(COORDS+['condition'],key), n=n, mean=mean, ci_low=low, ci_high=high,
                         interval_status=status, confidence=params['confidence']))
    frame = pd.DataFrame(rows)
    facts = {'metric': METRIC, 'selection_sources': [o.object_id for o in inputs['values']],
        'reading_sources': {o.facts['sample']: o.object_id for o in inputs['values']},
        'selection_samples': membership.loc[membership.interval_included, 'sample'].tolist(),
        'excluded_samples': membership.loc[~membership.interval_included, 'sample'].tolist(),
        'confidence': params['confidence'], 'independent_units': params['independent_units'],
        'interval_rule': 'Student t over finite evaluable independent units; singleton unestimable; n>=2 zero variance point interval'}
    dest = 'result/reference_drf_intervals/'
    (ctx.staging/dest).mkdir(parents=True,exist_ok=True)
    files={name:write_table(ctx,dest+name+'.parquet',table,facts,tsv=True)
           for name,table in {'intervals':frame,'membership':membership}.items()}
    return outputs(files,facts={name:facts for name in files},stats={'n_unestimable':int(frame.interval_status.eq('unestimable').sum())})

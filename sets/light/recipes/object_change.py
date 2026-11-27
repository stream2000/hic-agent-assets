"""object_change: the change of one per-object value (a score per domain, per loop, per bin, per gene) between
conditions, object by object, from a per-sample measure result.

Inputs: tables, a per-sample result ([{label, path, group, unit, pair_with}]); each sample's table is the result's
first table, or the table named `table` beside it in the same output folder. Params: value (the column), key (the
columns naming an object), reference_condition, conditions, change (difference | log2_ratio).

Per object: the samples of one biological unit are averaged first (one value per unit, as compare does), then the units
of each condition are averaged. change = condition mean minus reference mean (or log2 of their ratio, positive means
only). With registered pairs (a sample and its own control in the reference condition, pair_with), paired_change is
the mean over pairs of the sample's value minus its control's (or their log2 ratio). n_* count the units (and pairs)
with a finite value for that object, so a change from one unit per side is read as such.

Outputs: objects.tsv (one row per object and compared condition), units.tsv (the unit means per object), summary.tsv
(per condition: objects with a change, mean, median, and how many rose or fell). No test: the per-object changes are
a table for feature_association, site_track_profile or a figure; compare tests per-sample values."""
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result


def read_table(item, table):
    path = item['path']
    if table:
        from pathlib import Path
        path = Path(path).parent / f'{table}.tsv'
        if not path.is_file():
            have = sorted(p.stem for p in Path(item['path']).parent.glob('*.tsv'))
            raise ValueError(f"sample {item['label']}: no table {table!r} in its result (tables: {have})")
    return pd.read_csv(path, sep='\t')


def change_of(a, b, kind):
    """a relative to b: a - b, or log2(a / b) where both are positive."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if kind == 'difference':
        return a - b
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where((a > 0) & (b > 0), np.log2(a / b), np.nan)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    items = job['inputs']['tables']
    if not isinstance(items, list) or not items:
        raise ValueError('tables takes a per-sample measure result (one table per sample)')
    value, kind = p['value'], p['change']
    if not value:
        raise ValueError('value names the per-object column to compare (for instance domain_score)')
    if kind not in ('difference', 'log2_ratio'):
        raise ValueError(f"change is 'difference' or 'log2_ratio', got {kind!r}")
    frames, notes = [], []
    for item in items:
        t = read_table(item, p['table'])
        key = list(p['key']) if p['key'] else [c for c in ('chrom', 'start', 'end') if c in t.columns]
        if not key:
            raise ValueError(f"key: name the columns that identify an object (the table has {list(t.columns)})")
        missing = [c for c in key + [value] if c not in t.columns]
        if missing:
            raise ValueError(f"sample {item['label']}: columns {missing} are not in its table ({list(t.columns)})")
        if t.duplicated(key).any():
            raise ValueError(f"sample {item['label']}: the key {key} names {int(t.duplicated(key).sum())} objects twice; "
                             'add a column to key')
        part = t[key].copy()
        for c in key:
            part[c] = part[c].astype(str)
        part['value'] = pd.to_numeric(t[value], errors='coerce')
        frames.append(part.assign(sample=item['label'], condition=item.get('group', ''),
                                  unit=item.get('unit') or item['label'], pair_with=item.get('pair_with') or ''))
    data = pd.concat(frames, ignore_index=True)
    conds = list(dict.fromkeys(data.condition))
    ref = p['reference_condition']
    if not ref:
        raise ValueError(f'reference_condition: name the condition the others are compared with (conditions: {conds})')
    if ref not in conds:
        raise ValueError(f'reference_condition {ref!r} has no sample (conditions: {conds})')
    others = [c for c in (p['conditions'] or conds) if c != ref]
    unknown = [c for c in others if c not in conds]
    if unknown:
        raise ValueError(f'conditions {unknown} have no sample (conditions: {conds})')
    finite = data[np.isfinite(data.value)]
    units = finite.groupby(key + ['condition', 'unit'], sort=False).value.agg(['mean', 'size']).reset_index()
    units = units.rename(columns={'mean': 'unit_mean', 'size': 'n_libraries'})
    by_cond = units.groupby(key + ['condition'], sort=False).unit_mean.agg(['mean', 'size']).reset_index()
    objects = data[key].drop_duplicates().reset_index(drop=True)
    rows = []
    ref_part = by_cond[by_cond.condition.eq(ref)].drop(columns='condition').rename(
        columns={'mean': 'reference_mean', 'size': 'n_reference_units'})
    pairs = data[data.pair_with.ne('') & data.condition.isin(others)]
    values = data.set_index(key + ['sample']).value
    for cond in others:
        part = by_cond[by_cond.condition.eq(cond)].drop(columns='condition').rename(
            columns={'mean': 'condition_mean', 'size': 'n_condition_units'})
        frame = objects.merge(ref_part, on=key, how='left').merge(part, on=key, how='left')
        frame.insert(len(key), 'condition', cond)
        frame[['n_reference_units', 'n_condition_units']] = frame[['n_reference_units', 'n_condition_units']].fillna(0).astype(int)
        frame['change'] = change_of(frame.condition_mean, frame.reference_mean, kind)
        mine = pairs[pairs.condition.eq(cond)]
        mine = mine[mine.pair_with.isin(set(data.loc[data.condition.eq(ref), 'sample']))]
        if len(mine):
            ctl = values.reindex(pd.MultiIndex.from_frame(mine[key].assign(sample=mine.pair_with))).to_numpy(float)
            diffs = mine[key].assign(d=change_of(mine.value.to_numpy(float), ctl, kind))
            diffs = diffs[np.isfinite(diffs.d)]
            paired = diffs.groupby(key, sort=False).d.agg(['mean', 'size']).reset_index().rename(
                columns={'mean': 'paired_change', 'size': 'n_pairs'})
            frame = frame.merge(paired, on=key, how='left')
            frame['n_pairs'] = frame.n_pairs.fillna(0).astype(int)
        rows.append(frame)
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summary = []
    for cond in others:
        c = table.loc[table.condition.eq(cond), 'change'].to_numpy(float)
        c = c[np.isfinite(c)]
        summary.append(dict(condition=cond, reference_condition=ref, change=kind, n_objects=int(len(objects)),
                            n_with_change=len(c), mean_change=float(c.mean()) if len(c) else np.nan,
                            median_change=float(np.median(c)) if len(c) else np.nan,
                            n_increased=int((c > 0).sum()), n_decreased=int((c < 0).sum()),
                            n_reference_units=int(units.loc[units.condition.eq(ref), 'unit'].nunique()),
                            n_condition_units=int(units.loc[units.condition.eq(cond), 'unit'].nunique())))
    summary = pd.DataFrame(summary)
    tables = {}
    for name, frame in [('objects', table), ('units', units), ('summary', summary)]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.10g')
        tables[name] = path
    for row in summary.itertuples():
        if row.n_reference_units < 2 or row.n_condition_units < 2:
            notes.append(f'{row.condition} vs {ref}: {row.n_condition_units} unit(s) against {row.n_reference_units}; '
                         'each per-object change is a difference of single units, with no replicate spread')
    if kind == 'log2_ratio':
        notes.append('log2_ratio: objects with a mean of 0 or below on either side have no change')
    facts = dict(value=value, key=key, table=p['table'] or 'the result\'s first table', reference_condition=ref,
                 conditions=others, change=kind, samples=list(dict.fromkeys(data['sample'])),
                 units={c: sorted(units.loc[units.condition.eq(c), 'unit'].unique().tolist()) for c in [ref] + others},
                 seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

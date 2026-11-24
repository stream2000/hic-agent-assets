"""Fixed long summaries for imported or called intervals and registered features."""
import bioframe
import numpy as np
import pandas as pd

from ._common import COORDS, describe, on_analysed, outputs, read_table, write_table
from ._custardpy import registered_features

COLUMNS = ['feature_kind', 'sample', 'condition', 'region_id', 'metric', 'value',
           'numerator', 'denominator', 'n_features', 'set_id']
# Where a registered feature set comes from, as the dataset registry says it (files.features.<kind>: algorithm,
# resolution, path); empty for called sets, and the columns are left out when no row has them.
PROVENANCE = ['annotation_caller', 'annotation_resolution_bp', 'annotation_file']
HIST_COLUMNS = ['feature_kind', 'condition', 'metric', 'lower', 'upper', 'count', 'density', 'set_id']


def resolutions(value):
    """The registry's resolution of a feature file: one bin size (Arrowhead 25000), or the several a merged call was made
    at (HiCCUPS [5000, 10000, 25000]), written 5000/10000/25000; always text (a column mixing the two forms is not a
    number column); empty when the registry gives none."""
    if isinstance(value, (list, tuple)):
        return '/'.join(str(int(v)) for v in value) or None
    return None if value is None else str(int(value))


def jointly_evaluable(inputs):
    """Reference row index -> evaluable in every measured sample (contrast's boundary_change rule), and per
    call set the evaluable call rows; None without boundary measurements."""
    if not inputs.get('boundary_values'):
        return None, None
    reference = read_table(inputs['reference_set'][0].path)[0][COORDS].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(reference)
    values = pd.concat([read_table(o.path)[0] for o in inputs['boundary_values']], ignore_index=True)
    joint = np.logical_and.reduce([own.set_index(COORDS).reindex(index).n_eligible.fillna(0).to_numpy(bool)
                                   for _, own in values.groupby('sample', sort=False)])
    calls = {o.facts['sample']: read_table(o.path)[0].evaluable.to_numpy(bool) for o in inputs.get('calls', [])}
    return joint, calls


def run(ctx, inputs, params):
    rows, hist, with_lengths = [], [], set()

    def add(obj, frame, kind, set_id=None, record=None):
        set_id = set_id or obj.object_id
        provenance = ({} if record is None else dict(
            annotation_caller=record.get('algorithm'), annotation_resolution_bp=resolutions(record.get('resolution')),
            annotation_file=record.get('path')))
        # a text table read back parses chromosome names without a prefix (1, 21, X) as numbers: names stay text
        frame = frame.astype({c: str for c in ('chrom', 'chrom1', 'chrom2') if c in frame})
        paired = kind == 'loop' or 'chrom1' in frame
        if paired:
            frame = frame.loc[frame.chrom1.eq(frame.chrom2)].copy()
            frame = on_analysed(frame, params['chroms'], describe(obj), ('chrom1', 'chrom2'))
        else:
            frame = on_analysed(frame, params['chroms'], describe(obj))
        partitions = [('all', frame)]
        if 'chrom' in params['group_by']:
            partitions += list(frame.groupby('chrom1' if paired else 'chrom', sort=False, observed=True))
        for region, part in partitions:
            n = len(part)
            base = dict(feature_kind=kind, set_id=set_id, sample=obj.facts.get('sample'),
                        condition=obj.facts.get('condition'), region_id=str(region), n_features=n, **provenance)
            def metric(name, value, numerator=None, denominator=None):
                rows.append({**base, 'metric': name, 'value': value,
                             'numerator': numerator, 'denominator': denominator})
            metric(kind + '_count', n, n)
            if kind == 'boundary':
                if 'evaluable' in part:
                    metric('boundary_evaluable_count', int(part.evaluable.sum()))
                return_lengths = False
            else:
                return_lengths = True
            if not return_lengths:
                continue
            with_lengths.add(kind)
            if paired and kind == 'loop':
                length = np.abs((part.start2.to_numpy(float) + part.end2.to_numpy(float)
                                - part.start1.to_numpy(float) - part.end1.to_numpy(float)) / 2)
            elif paired:
                # Registered Arrowhead blocks are BEDPE; preserve the block span.
                length = np.maximum(part.end1, part.end2) - np.minimum(part.start1, part.start2)
            else:
                length = (part.end - part.start).to_numpy(float)
                merged = bioframe.merge(part[COORDS]) if n else part
                coverage = int((merged.end - merged.start).sum()) if n else 0
                metric(kind + '_coverage_bp', coverage, coverage)
            metric(kind + '_length_median_bp', float(np.median(length)) if n else np.nan)
            # A second and third view of the same distribution, so a length shift can be checked on more than one statistic.
            metric(kind + '_length_mean_bp', float(np.mean(length)) if n else np.nan)
            metric(kind + '_length_q25_bp', float(np.quantile(length, .25)) if n else np.nan)
            metric(kind + '_length_q75_bp', float(np.quantile(length, .75)) if n else np.nan)
            positive = np.asarray(length)[np.asarray(length) > 0]
            bins = pd.Series(np.floor(params['bins_per_decade'] * np.log10(positive)).astype(int)).value_counts()
            mode = int(bins.index[bins.eq(bins.max())].min()) if len(bins) else None
            metric(kind + '_length_peak_bp', 10 ** ((mode + .5) / params['bins_per_decade']) if mode is not None else np.nan)
            for index, count in bins.sort_index().items():
                lower, upper = 10 ** (index / params['bins_per_decade']), 10 ** ((index + 1) / params['bins_per_decade'])
                hist.append(dict(feature_kind=kind, set_id=set_id, condition=obj.facts.get('condition'), metric=kind + '_length_bp:' + str(region),
                                 lower=lower, upper=upper, count=int(count), density=count / len(positive) / (upper - lower)))

    for obj in inputs['matrices']:
        for kind in params['feature_kinds']:
            registered, record, _ = registered_features(obj, kind, params['chroms'],
                                                       missing=f"{obj.facts['sample']}: no registered {kind}; supply called sets explicitly")
            add(obj, registered, kind, obj.object_id + ':' + kind, record)
    for slot, kind in [('boundaries', 'boundary'), ('loops', 'loop'), ('domains', 'domain'), ('tads', 'tad'), ('peaks', 'peak')]:
        for obj in inputs[slot]:
            add(obj, read_table(obj.path)[0], kind)
    joint, evaluable_calls = jointly_evaluable(inputs)
    # The reference is recognised by its sample label, not its object id: a reused relations object keeps
    # the ids of the run that computed it.
    reference = ({k: inputs['reference_set'][0].facts.get(k) for k in ('sample', 'condition')}
                 if joint is not None else None)
    for obj in inputs['relations']:
        frame, relation_meta = read_table(obj.path)
        match = relation_meta.get('parameters', {}).get('operation') == 'match'
        for (left, right), group in frame.groupby(['left_set_id', 'right_set_id'], sort=False):
            pairs = group.loc[group.left_id.notna()]
            hits = pairs.loc[pairs.right_id.notna()]
            right_facts = obj.facts.get('right_sets', {}).get(right, {})
            if joint is not None and obj.facts.get('left_sets', {}).get(left) == reference:
                # Same denominator and numerator as contrast's boundary_change_summary: reference boundaries
                # evaluable in every measured sample, retained through an evaluable call.
                pairs = pairs.loc[joint[pairs.left_id.astype(int).to_numpy()]]
                hits = pairs.loc[pairs.right_id.notna()]
                hits = hits.loc[evaluable_calls[right_facts['sample']][hits.right_id.astype(int).to_numpy()]]
            n, matched = pairs.left_id.nunique(), hits.left_id.nunique()
            if match:
                metrics = [('n_reference', n, n, None), ('n_retained_any', matched, matched, n),
                           ('frac_retained_any', matched / n if n else np.nan, matched, n),
                           ('n_lost', n - matched, n - matched, n),
                           ('n_new', group.loc[group.relation.eq('new'), 'right_id'].nunique(), None, None)]
            else:
                metrics = [('n_left', n, n, None), ('n_matched', matched, matched, n),
                           ('fraction_matched', matched / n if n else np.nan, matched, n)]
            for metric, value, numerator, denominator in metrics:
                rows.append(dict(feature_kind='relation', set_id=left + ':' + right, sample=right_facts.get('sample'),
                                 condition=right_facts.get('condition', right), region_id='all',
                                 metric=metric, value=value, numerator=numerator, denominator=denominator, n_features=n,
                                 tolerance_bp=int(relation_meta['tolerance_bp']) if match else None))
    for obj in inputs.get('metrics', []):
        frame = read_table(obj.path)[0]
        conditions = {matrix.facts['sample']: matrix.facts['condition'] for matrix in inputs['matrices']}
        for sample, group in frame.groupby('sample', sort=False):
            counts = {row.metric.removesuffix('_count'): int(row.value)
                      for row in group.itertuples() if row.metric.endswith('_count')}
            for row in group.itertuples():
                kind = row.metric.split('_')[0]
                rows.append(dict(feature_kind='metric', set_id=obj.object_id, sample=sample, condition=conditions[sample],
                                 region_id='all', metric=row.metric, value=row.value,
                                 numerator=row.value if row.metric.endswith('_count') else None,
                                 denominator=None, n_features=counts[kind]))
    if inputs.get('measurements'):
        table = pd.concat([read_table(obj.path)[0] for obj in inputs['measurements']], ignore_index=True)
        summaries = []
        for (sample, seed, metric), part in table.groupby(['sample', 'depth_seed', 'metric'], sort=True):
            paired = part.loc[part.paired_finite]
            values = dict(n_positions=len(part), n_paired=len(paired), n_missing=int((~part.paired_finite).sum()),
                          mean_before=paired.value_before.mean(), mean_after=paired.value_after.mean(),
                          mean_delta=paired.delta.mean(), median_delta=paired.delta.median(),
                          mean_abs_delta=paired.delta.abs().mean(), max_abs_delta=paired.delta.abs().max())
            summaries.append(dict(sample=sample, seed=int(seed), metric=metric, **values))
            for name, value in values.items():
                rows.append(dict(feature_kind='depth_comparison', set_id='depth_comparison', sample=sample, condition=None,
                                 depth_seed=int(seed), region_id='all', metric=metric + ':' + name, value=value,
                                 numerator=None, denominator=len(paired), n_features=len(part)))
        summary = pd.DataFrame(summaries)
        spread = summary.groupby(['sample', 'metric']).agg(
            n_seeds=('seed', 'nunique'), mean_delta=('mean_delta', 'mean'),
            min_delta=('mean_delta', 'min'), max_delta=('mean_delta', 'max'),
            min_paired=('n_paired', 'min'), max_missing=('n_missing', 'max')).reset_index()
        for row in spread.itertuples(index=False):
            for name in ['n_seeds', 'mean_delta', 'min_delta', 'max_delta', 'min_paired', 'max_missing']:
                rows.append(dict(feature_kind='depth_comparison', set_id='depth_comparison', sample=row.sample, condition=None,
                                 region_id='seeds', metric=row.metric + ':' + name, value=getattr(row, name),
                                 numerator=None, denominator=None, n_features=int(row.min_paired)))
    facts = dict(parameters=params, sources=[o.object_id for group in inputs.values() for o in group],
                 count_unit='input feature rows; relation fractions count distinct left_id',
                 loop_length='absolute cis anchor midpoint separation; trans excluded',
                 peak='geometric center of fixed log bin; shortest tied mode; descriptive only')
    kinds = '+'.join(slot for slot, objects in inputs.items() if objects and
                     slot not in ('reference_set', 'calls', 'boundary_values') and
                     (slot != 'matrices' or params['feature_kinds']))
    key = str(params['label']) + '/' + kinds
    if params.get('window') is not None:
        key = f"w{params['window']}/" + key
    (ctx.staging / 'result' / 'feature_summary' / key).mkdir(parents=True, exist_ok=True)
    # Identity columns only where the dimension exists: window_bp (window analyses), tolerance_bp (match
    # relations), depth_seed (depth comparisons).
    table = pd.DataFrame(rows, columns=COLUMNS + ['tolerance_bp', 'depth_seed'] + PROVENANCE)
    table = table.drop(columns=[c for c in ('tolerance_bp', 'depth_seed', *PROVENANCE) if table[c].isna().all()])
    histogram = pd.DataFrame(hist, columns=HIST_COLUMNS)
    if params.get('window') is not None:
        table.insert(0, 'window_bp', int(params['window']))
        histogram.insert(0, 'window_bp', int(params['window']))
    for column in ('tolerance_bp', 'depth_seed'):
        if column in table:
            table.insert(1 if 'window_bp' in table else 0, column, table.pop(column).astype('Int64'))
    summary = write_table(ctx, f'result/feature_summary/{key}/summary.parquet', table, facts, tsv=True)
    histogram = write_table(ctx, f'result/feature_summary/{key}/histogram.parquet', histogram, facts, tsv=True)
    return outputs(files={'summary': summary, 'histogram': histogram},
                   facts={'summary': facts, 'histogram': facts}, stats={'n_metrics': len(rows),
                   **({} if with_lengths else {'unused_params': {
                       'bins_per_decade': 'the input is only boundary sets (or empty): no length distribution'}})})

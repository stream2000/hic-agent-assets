"""Union coverage and source-ordered TAD annotation; no biological answers."""
import numpy as np
import pandas as pd
from ._common import COORDS, one, outputs, read_table, write_table
from .compartment_reference_classes import CLASSES


def union_length(intervals):
    total, stop = 0, None
    for start, end in sorted(intervals):
        if stop is None or start > stop:
            total += end - start
        elif end > stop:
            total += end - stop
        stop = end if stop is None else max(stop, end)
    return total


def validate_intervals(frame):
    if frame[COORDS].isna().any().any() or (frame.start < 0).any() or (frame.end <= frame.start).any():
        raise ValueError('intervals need nonnegative starts and positive half-open lengths')
    if ((frame[['start', 'end']] % 1) != 0).any().any():
        raise ValueError('interval coordinates must be integers')


def coverage(domains, bins, regions, chroms=()):
    validate_intervals(domains)
    validate_intervals(bins)
    # Exact duplicates cannot double count; conflicting cross-class overlap is invalid reference data.
    bins = bins.drop_duplicates(COORDS + ['class'])
    for _, group in bins.groupby('chrom'):
        ordered = group.sort_values(['start', 'end'])
        active = []
        for row in ordered.to_dict('records'):
            active = [r for r in active if r['end'] > row['start']]
            if any(r['class'] != row['class'] for r in active):
                raise ValueError('overlapping reference bins have conflicting classes')
            active.append(row)
    frame = domains[COORDS].drop_duplicates().reset_index(drop=True)
    frame['feature_id'] = frame.chrom.astype(str) + ':' + frame.start.astype(str) + '-' + frame.end.astype(str)
    rows = []
    for d in frame.itertuples(index=False):
        b = bins.loc[bins.chrom.eq(d.chrom) & bins.start.lt(d.end) & bins.end.gt(d.start)]
        length = d.end - d.start
        clipped = lambda part: [(max(d.start, int(r.start)), min(d.end, int(r.end))) for r in part.itertuples()]
        class_bp = {c: union_length(clipped(b.loc[b['class'].eq(c)])) for c in CLASSES}
        fractions = {c: class_bp[c] / length for c in CLASSES}
        reference_bp = union_length(clipped(b))
        missing_bp = union_length(clipped(b.loc[~np.isfinite(b.E1)]))
        # Reference E1 of the domain: finite bin E1 weighted by each bin's bases inside the domain (a bin the
        # domain only partly covers counts by its overlap, not as a whole bin).
        finite = b.loc[np.isfinite(b.E1)]
        weights = np.array([end - start for start, end in clipped(finite)], float)
        e1_bp = float(weights.sum())
        e1_mean = float((finite.E1.to_numpy(float) * weights).sum() / e1_bp) if e1_bp else np.nan
        classified_bp = union_length(clipped(b.loc[b['class'].isin(CLASSES)]))
        contained = [name for chrom, start, end, name in regions
                     if chrom == d.chrom and d.start >= start and d.end <= end]
        # a domain on a chromosome the run's chroms leaves out is not a reference-outside or view-crossing domain: it was
        # never analysed (chrX domains of a registered TAD set under the autosome default, fig6 paper run 2026-11-17)
        status = ('excluded_by_chroms' if chroms and d.chrom not in chroms else
                  'measurable' if len(contained) == 1 else 'outside_or_crosses_view')
        rows.append(dict(chrom=d.chrom, start=d.start, end=d.end, feature_id=d.feature_id,
                         **{c + '_fraction': fractions[c] for c in CLASSES},
                         # the exact integer bases the annotation rule is decided on (the fractions are for reading)
                         **{c + '_bp': class_bp[c] for c in CLASSES},
                         reference_e1_mean=e1_mean, reference_e1_bp=int(e1_bp),
                         domain_bp=length, reference_bp=reference_bp, classified_bp=classified_bp,
                         missing_pc1_bp=missing_bp, unclassified_bp=reference_bp-classified_bp, outside_reference_bp=length-reference_bp,
                         region=contained[0] if len(contained) == 1 else '', contact_status=status))
    return pd.DataFrame(rows)


def run(ctx, inputs, params):
    source, ref = one(inputs, 'domains'), one(inputs, 'bins')
    annotations = coverage(read_table(source.path)[0], read_table(ref.path)[0], ref.facts['regions']['regions'],
                           set(params['chroms'] or ()))
    domains = annotations.loc[annotations.contact_status.eq('measurable'), COORDS + ['feature_id', 'region']].copy()
    domains = domains.assign(set_id=None, score=np.nan, parent_id='', level=0,
                             method_id='fixed_external_tads')
    where = 'result/compartment_domain_coverage'
    (ctx.staging / where).mkdir(parents=True)
    meta = dict(reference_set=source.object_id, reference_pc1=ref.facts['reference_pc1'],
                parameters=params, regions=ref.facts['regions'], called_on=source.facts.get('called_on', []),
                derivation='fixed external intervals; exact duplicate coordinates collapsed; union class coverage',
                reference_e1_rule='reference_e1_mean: finite reference E1 of overlapping bins weighted by overlap bases '
                                  'inside the domain; reference_e1_bp: those bases')
    return outputs({'coverage': write_table(ctx, where + '/coverage.parquet', annotations, meta, tsv=True),
                    'domains': write_table(ctx, 'domains.parquet', domains, meta)},
                   {'coverage': meta, 'domains': meta})

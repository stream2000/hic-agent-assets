"""Measurement verb: loops, sample against sample -- how many of one sample's own loops the other sample also calls,
and each sample's loop count and median length.

calls: each sample's own loop set (one per sample; deduplicated with fixed_loops). For every ordered pair (A, B) of
samples: a loop of A is retained in B when B has a loop with the same chromosomes and both anchors within
the inclusive matching distance (10 kb at starts and ends by default, or a supplied starts-only tolerance). frac_retained_in_b
= retained / A's loops. Read with pair_contrast (similarity, directional): A in the reference and B in another
condition is the retention of the reference's loops; A in the other condition and B in the reference is the
reverse (1 - frac is the share of A's loops that are new). When A has no loops the share is undefined (NaN, reason in
`not_evaluable`); when only B has none, none of A's loops is retained (0, a real value, as match_loops gives). In the
summary a sample whose calling ran and found no loop has loop_count 0, a real count (the lead 11-15: CTCF loss
removing every loop is what the count answers; sample_pair_difference gives 0 against n > 0 an infinite log ratio);
the statistics of its loops' lengths are NaN with the reason (cannot be estimated: 0 loops). A sample whose calling
did not run or failed has no table at all, so it is missing, not 0.

summary: per sample loop_count and loop_length_median_bp (anchor-midpoint distance), long table (metric, value),
for sample_pair_difference; loop_source names the detector and resolution the sample's loops come from (cooltools dots at
the analysis bin size, or the registered calls with the registry's detector and resolutions), so a count is read as a count
of that; also loop_length_mean_bp, loop_length_q25_bp, loop_length_q75_bp and loop_length_q90_bp,
the other statistics of the same lengths, so a card can say when they move in opposite directions (the median down and
the mean up: a few long loops left, not loops getting shorter). loop_length_q90_bp is the upper tail: the 90th
percentile of the sample's loop lengths, numpy.quantile's default linear interpolation (Hyndman & Fan 1996, type 7),
a descriptive statistic by the usual convention for the upper end of a skewed length distribution; the median
and the quartiles say nothing about a tail that thins or thickens above the 75th percentile, which the mean (pulled by
the few longest loops) can only hint at. status: per pair and per loop of A, retained or not (loop_index is the loop's row in A's
set as read, the id overlap_intervals gives its anchors as '<loop_index>:1|2')."""
from itertools import permutations

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .interval_relations import loop_anchor_widths, loop_length, loop_match_options, loop_matching_reading, loop_pairs
from .measure_features import feature_ids
from .overview_science import BEDPE

PAIR_COLUMNS = ['condition_a', 'sample_a', 'condition_b', 'sample_b', 'n_called_a', 'n_called_b', 'n_retained_in_b',
                'frac_retained_in_b', 'not_evaluable']
DEPTH_COLUMNS = ["matched_cis_contacts", "target_cis_contacts"]
SUMMARY_COLUMNS = ['sample', 'condition', 'metric', 'value', 'not_evaluable', 'loop_source', *DEPTH_COLUMNS]
RESOLUTION_COLUMNS = ['sample', 'condition', 'resolution_bp', 'n_loops', 'share', 'loop_length_median_bp', 'n_total', 'loop_source']
STATUS_COLUMNS = ['sample_a', 'condition_a', 'sample_b', 'condition_b', 'loop_index', 'feature_id'] + BEDPE + ['retained']


def run(ctx, inputs, params):
    match = loop_match_options(params)
    tolerance = match['tolerance_bp']
    calls, condition_of, source, depths = {}, {}, {}, {}
    for obj in inputs['calls']:
        frame = read_table(obj.path)[0][BEDPE].copy()
        frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str)
        calls[obj.facts['sample']] = frame.reset_index(drop=True)
        condition_of[obj.facts['sample']] = obj.facts['condition']
        source[obj.facts['sample']] = obj.facts.get('loop_source', '')
        depths[obj.facts['sample']] = {key: obj.facts.get(key) for key in DEPTH_COLUMNS}
    empty = 'cannot be estimated: 0 loops'
    summary = []
    for sample, frame in calls.items():
        reason = empty if frame.empty else ''
        summary += [dict(sample=sample, condition=condition_of[sample], metric='loop_count',
                         value=float(len(frame)), not_evaluable='', loop_source=source[sample], **depths[sample]),
                    dict(sample=sample, condition=condition_of[sample], metric='loop_length_median_bp',
                         value=float(np.median(loop_length(frame))) if len(frame) else np.nan, not_evaluable=reason,
                         loop_source=source[sample])]
        lengths = np.asarray(loop_length(frame), float) if len(frame) else np.array([])
        for metric, value in (('loop_length_mean_bp', lambda x: np.mean(x)), ('loop_length_q25_bp', lambda x: np.quantile(x, 0.25)),
                              ('loop_length_q75_bp', lambda x: np.quantile(x, 0.75)),
                              ('loop_length_q90_bp', lambda x: np.quantile(x, 0.90))):
            summary.append(dict(sample=sample, condition=condition_of[sample], metric=metric,
                                value=float(value(lengths)) if len(lengths) else np.nan, not_evaluable=reason,
                                loop_source=source[sample]))
    # the resolution mix of each sample's calls: a list that merges calls of several resolutions (Juicer HiCCUPS merged
    # 5/10/25 kb) carries each loop at the width of its own bin, so the width is the resolution the loop was called at;
    # the shares differ between samples (a shallower sample keeps fewer fine calls), and so do count and length
    resolution = []
    for sample, frame in calls.items():
        widths = (frame.end1 - frame.start1).to_numpy(int) if len(frame) else np.array([], int)
        lengths = np.asarray(loop_length(frame), float) if len(frame) else np.array([])
        for width in sorted(set(widths)):
            keep = widths == width
            resolution.append(dict(sample=sample, condition=condition_of[sample], resolution_bp=int(width), n_loops=int(keep.sum()),
                                   share=float(keep.mean()), loop_length_median_bp=float(np.median(lengths[keep])),
                                   n_total=len(frame), loop_source=source[sample]))
    rows, status = [], []
    for a, b in permutations(calls, 2):
        own, other = calls[a], calls[b]
        hit = np.isin(np.arange(len(own)), loop_pairs(own, other, **match)['i']) if len(own) and len(other) else \
            np.zeros(len(own), bool)
        reason = f'{a}: {empty}' if own.empty else ''
        rows.append(dict(condition_a=condition_of[a], sample_a=a, condition_b=condition_of[b], sample_b=b,
                         n_called_a=len(own), n_called_b=len(other), n_retained_in_b=int(hit.sum()),
                         frac_retained_in_b=float(hit.mean()) if not reason else np.nan, not_evaluable=reason))
        if len(own):
            status.append(own.assign(sample_a=a, condition_a=condition_of[a], sample_b=b, condition_b=condition_of[b],
                                     loop_index=np.arange(len(own)), feature_id=feature_ids(own), retained=hit))
    ident = identity(params, tolerance_bp=tolerance)
    facts = {'match_tolerance_bins': params['match_tolerance_bins'], 'tolerance_bp': tolerance,
             'samples': {s: condition_of[s] for s in calls}}
    key = (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else
           params['result_key'] + '/' if params['result_key'] else '')
    where = 'result/loop_pair_retention/' + key
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    frames = {'pairs': pd.DataFrame(rows, columns=PAIR_COLUMNS),
              'summary': pd.DataFrame(summary, columns=SUMMARY_COLUMNS),
              'resolution': pd.DataFrame(resolution, columns=RESOLUTION_COLUMNS),
              'status': pd.concat(status, ignore_index=True)[STATUS_COLUMNS] if status else
              pd.DataFrame(columns=STATUS_COLUMNS)}
    summary_ident = {k: v for k, v in ident.items() if k != 'tolerance_bp'}
    files = {name: write_table(ctx, where + name + '.parquet',
                               with_identity(frame, summary_ident if name in ('summary', 'resolution') else ident), facts, tsv=True)
             for name, frame in frames.items()}
    return outputs(files, facts={name: facts for name in files},
                   stats={'n_pairs': len(rows), 'n_samples_without_loops': sum(f.empty for f in calls.values()),
                          **({'settings': {'Loop matching': loop_matching_reading(loop_anchor_widths(calls.values()), **match)}} if rows else {})})

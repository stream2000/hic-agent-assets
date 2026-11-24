"""Measurement verb: domains, sample against sample -- how many of one sample's own domains the other sample also
calls, by overlap of the intervals.

calls: each sample's own domain set (one per sample, every domain the caller reports). For every ordered pair (A, B)
of samples, a domain of A is kept in B when some domain of B overlaps it reciprocally by at least overlap_fraction:
the overlap is at least that fraction of A's length and at least that fraction of B's length. This is the rule of
`bedtools intersect -f <fraction> -r -u` (A's records that have such a B record; BED half-open intervals, lengths
end - start; bedtools compares the two single-precision fractions with >=). frac_retained_in_b = kept / all of A's
domains. Read with pair_contrast (similarity, directional): A in the control condition and B in another condition
is the kept fraction of the control's domains; with A in the other condition and B in the control, 1 - frac is the
share of A's domains that the control does not have.

Two further readings of the same overlaps are given beside the primary one, the other forms in the study papers:
n_a_fraction (bedtools -f without -r: the overlap is at least the fraction of A only) and n_jaccard (some B domain
has overlap / (len A + len B - overlap) at least the fraction). They are not interchangeable with the primary
number: reciprocal >= f implies the A-only form, and Jaccard >= f implies the reciprocal form.

When A has no domain the fraction is undefined (NaN, the reason in not_evaluable); when only B has none, none of
A's domains is kept (0, a real value). status: per pair and per domain of A, kept or not, with the best partner
(domain of B with the largest Jaccard) and its Jaccard, the A-fraction and the B-fraction of the overlap."""
from itertools import permutations

import numpy as np
import pandas as pd

from ._common import identity, match_chromosomes, outputs, read_table, with_identity, write_table

PAIR_COLUMNS = ['condition_a', 'sample_a', 'condition_b', 'sample_b', 'n_called_a', 'n_called_b', 'n_retained_in_b',
                'frac_retained_in_b', 'n_a_fraction', 'frac_a_fraction', 'n_jaccard', 'frac_jaccard', 'not_evaluable']
STATUS_COLUMNS = ['sample_a', 'condition_a', 'sample_b', 'condition_b', 'domain_index', 'chrom', 'start', 'end',
                  'retained', 'best_start_b', 'best_end_b', 'best_jaccard', 'best_overlap_a', 'best_overlap_b']


def overlaps(own, other):
    """One row per overlapping pair of domains of the same chromosome: the index of A's domain (i), of B's (j), the
    overlap in bases, and the fraction of A's and of B's length it covers (single precision, as bedtools)."""
    rows = []
    for chrom, a in own.groupby('chrom', sort=False):
        b = other.loc[other.chrom.eq(chrom)]
        if b.empty:
            continue
        sa, ea = a.start.to_numpy('int64'), a.end.to_numpy('int64')
        sb, eb = b.start.to_numpy('int64'), b.end.to_numpy('int64')
        overlap = np.minimum(ea[:, None], eb[None, :]) - np.maximum(sa[:, None], sb[None, :])
        i, j = np.nonzero(overlap > 0)
        rows.append(pd.DataFrame({'i': a.index.to_numpy()[i], 'j': b.index.to_numpy()[j], 'overlap': overlap[i, j],
                                  'len_a': (ea - sa)[i], 'len_b': (eb - sb)[j]}))
    frame = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        {'i': [], 'j': [], 'overlap': [], 'len_a': [], 'len_b': []}).astype('int64')
    ov = frame.overlap.to_numpy('float32')
    frame['frac_a'] = ov / frame.len_a.to_numpy('float32')
    frame['frac_b'] = ov / frame.len_b.to_numpy('float32')
    frame['jaccard'] = frame.overlap / (frame.len_a + frame.len_b - frame.overlap)
    return frame


def kept(pairs, n, fraction):
    """Boolean per domain of A (index 0..n-1): a partner with the reciprocal / A-only / Jaccard fraction >= f."""
    f = np.float32(fraction)
    out = {}
    for name, ok in (('reciprocal', (pairs.frac_a.to_numpy() >= f) & (pairs.frac_b.to_numpy() >= f)),
                     ('a_fraction', pairs.frac_a.to_numpy() >= f),
                     ('jaccard', pairs.jaccard.to_numpy() >= fraction)):
        flag = np.zeros(n, bool)
        flag[pairs.i.to_numpy()[ok]] = True
        out[name] = flag
    return out


def run(ctx, inputs, params):
    fraction = float(params['overlap_fraction'])
    if not 0 < fraction <= 1:
        raise ValueError(f'overlap_fraction must be in (0, 1], not {fraction}')
    calls, condition_of = {}, {}
    for obj in inputs['calls']:
        frame = read_table(obj.path)[0][['chrom', 'start', 'end']].copy()
        frame['chrom'] = frame.chrom.astype(str)
        calls[obj.facts['sample']] = frame.reset_index(drop=True)
        condition_of[obj.facts['sample']] = obj.facts['condition']
    objects = {obj.facts['sample']: obj for obj in inputs['calls']}
    rows, status = [], []
    for a, b in permutations(calls, 2):
        own, other = calls[a], calls[b]
        pairs = overlaps(own, match_chromosomes(own, other, objects[a], objects[b]))
        flags = kept(pairs, len(own), fraction)
        reason = f'{a}: cannot be estimated: 0 domains' if own.empty else ''
        n = {k: int(v.sum()) for k, v in flags.items()}
        frac = {k: (float(v.mean()) if not reason else np.nan) for k, v in flags.items()}
        rows.append(dict(condition_a=condition_of[a], sample_a=a, condition_b=condition_of[b], sample_b=b,
                         n_called_a=len(own), n_called_b=len(other),
                         n_retained_in_b=n['reciprocal'], frac_retained_in_b=frac['reciprocal'],
                         n_a_fraction=n['a_fraction'], frac_a_fraction=frac['a_fraction'],
                         n_jaccard=n['jaccard'], frac_jaccard=frac['jaccard'], not_evaluable=reason))
        if len(own):
            # a kept domain's best partner is the largest-Jaccard one among the partners that keep it (reciprocal
            # rule), so status never shows retained with a partner below f; otherwise the largest Jaccard overall
            f = np.float32(fraction)
            pairs = pairs.assign(qualifies=(pairs.frac_a.to_numpy() >= f) & (pairs.frac_b.to_numpy() >= f))
            best = pairs.sort_values(['i', 'qualifies', 'jaccard', 'j'], ascending=[True, False, False, True]).drop_duplicates('i').set_index('i')
            detail = own.assign(sample_a=a, condition_a=condition_of[a], sample_b=b, condition_b=condition_of[b],
                                domain_index=np.arange(len(own)), retained=flags['reciprocal'])
            detail['best_start_b'] = detail.index.map(lambda k: other.start[best.j[k]] if k in best.index else np.nan)
            detail['best_end_b'] = detail.index.map(lambda k: other.end[best.j[k]] if k in best.index else np.nan)
            detail['best_jaccard'] = best.jaccard.reindex(detail.index).to_numpy()
            detail['best_overlap_a'] = best.frac_a.reindex(detail.index).to_numpy()
            detail['best_overlap_b'] = best.frac_b.reindex(detail.index).to_numpy()
            status.append(detail)
    ident = identity(params, window_bp=params['window'], overlap_fraction=f'{fraction:g}')   # text: a label, not a float repr
    facts = {'overlap_fraction': fraction, 'window': params['window'], 'samples': {s: condition_of[s] for s in calls}}
    key = (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else
           params['result_key'] + '/' if params['result_key'] else '')
    window = f"w{params['window']}/" if params['window'] is not None else ""
    where = "result/domain_pair_retention/" + window + key
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    frames = {'pairs': pd.DataFrame(rows, columns=PAIR_COLUMNS),
              'status': pd.concat(status, ignore_index=True)[STATUS_COLUMNS] if status else
              pd.DataFrame(columns=STATUS_COLUMNS)}
    files = {name: write_table(ctx, where + name + '.parquet', with_identity(frame, ident), facts, tsv=True)
             for name, frame in frames.items()}
    return outputs(files, facts={name: facts for name in files},
                   stats={'n_pairs': len(rows), 'n_samples_without_domains': int(sum(f.empty for f in calls.values()))})

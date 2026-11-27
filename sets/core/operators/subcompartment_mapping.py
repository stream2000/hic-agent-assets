"""Group the classes of one subcompartment partition into A-like and B-like, and name them when a reference partition is given.

One row per class (the joint class labels of the odd and even fits are one class), from the sample's bins:
- the side: the class's mean E1 over its bins and the Spearman correlation of E1 with the class's membership across all bins;
  A when both are positive, B when both are negative, blank when they disagree or the sample has no E1 track;
- the name: only with a reference partition (a domain set whose name column labels its intervals). Each class takes the
  reference name of the greatest Jaccard overlap of bases, with the score, the runner-up and its score. Without a
  reference no class is named. The reference's bases are restricted to the bins this partition covers, so a reference
  that spans chromosomes the fit left out does not lower every score.
`class_segments` is the partition's own segments with the name column replaced by the mapped name where a class has one."""
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy import stats

from . import _chromnames
from ._common import outputs, read_table, write_table
from ._interval_classes import class_intervals

COLUMNS = ['sample', 'condition', 'class', 'n_bins', 'n_bases', 'mean_e1', 'e1_correlation', 'n_bins_with_e1', 'side',
           'side_status', 'name', 'jaccard', 'overlap_bp', 'runner_up', 'runner_up_jaccard', 'name_status']
SIDE_BASIS = ('a class is A when its mean E1 and the Spearman correlation of E1 with its membership are both positive, B when '
              'both are negative (library choice: the Rao 2014 Extended Procedures that group the classes were not '
              'available; the main text groups the classes by their correlation with the A and B compartments)')


def _key(chrom):
    return _chromnames.key(str(chrom))


def e1_by_bin(tracks):
    """{chromosome key: (starts, ends, E1)} of the E1 track objects of one sample, concatenated."""
    if not tracks:
        return None
    frame = pd.concat([read_table(t.path)[0] for t in tracks], ignore_index=True)
    if 'E1' not in frame:
        raise ValueError('the E1 track has no E1 column')
    frame = frame.assign(key=frame['chrom'].map(_key))
    return frame.set_index(['key', 'start', 'end'])['E1']


def bin_e1(bins, track):
    """E1 of each bin (NaN where the track has none); no shared bin at all is an error, never a silent blank."""
    if track is None:
        return np.full(len(bins), np.nan)
    index = pd.MultiIndex.from_arrays([bins['chrom'].map(_key), bins['start'], bins['end']])
    found = track[~track.index.duplicated()].reindex(index)
    if len(bins) and found.isna().all() and not index.isin(track.index).any():
        raise ValueError(f'No E1 bin coordinates matched. Partition chromosomes: {sorted(set(bins.chrom.astype(str)))}. '
                         f'E1 chromosomes: {sorted(set(i[0] for i in track.index))}. Check assembly and bin size.')
    return found.to_numpy(float)


def sides(bins, e1):
    """Per class: n_bins, bases, mean E1, Spearman rho of E1 with membership, and the side the two give."""
    values = bin_e1(bins, e1)
    finite = np.isfinite(values)
    rows = []
    for label, part in bins.groupby('state', sort=True):
        member = (bins['state'] == label).to_numpy()
        n_e1 = int((member & finite).sum())
        mean = float(values[member & finite].mean()) if n_e1 else np.nan
        rho = np.nan
        if n_e1 >= 2 and finite.sum() > n_e1:     # membership must vary among the bins with E1
            rho = float(stats.spearmanr(member[finite].astype(float), values[finite]).statistic)
        if e1 is None:
            side, status = '', 'no_e1'
        elif not n_e1:
            side, status = '', 'class_has_no_e1'
        elif not np.isfinite(rho):
            side, status = '', 'correlation_undefined'
        # library choice (SIDE_BASIS): mean_e1 and e1_correlation are printed beside side_status [A284]
        elif mean > 0 and rho > 0:
            side, status = 'A', 'agree'
        elif mean < 0 and rho < 0:
            side, status = 'B', 'agree'
        else:
            side, status = '', 'disagree'
        rows.append({'class': label, 'n_bins': int(member.sum()), 'n_bases': int((part['end'] - part['start']).sum()),
                     'mean_e1': mean, 'e1_correlation': rho, 'n_bins_with_e1': n_e1, 'side': side, 'side_status': status})
    return pd.DataFrame(rows)


def union_coverage(starts, ends):
    """The disjoint sorted intervals that cover the union of [start, end), with the length before each one."""
    order = np.argsort(starts, kind='stable')
    starts, ends = np.asarray(starts)[order], np.asarray(ends)[order]
    merged_s, merged_e = [], []
    for s, e in zip(starts, ends):
        if merged_e and s <= merged_e[-1]:
            merged_e[-1] = max(merged_e[-1], e)
        else:
            merged_s.append(s)
            merged_e.append(e)
    merged_s, merged_e = np.array(merged_s, dtype=np.int64), np.array(merged_e, dtype=np.int64)
    before = np.concatenate([[0], np.cumsum(merged_e - merged_s)])[:-1] if len(merged_s) else np.array([], dtype=np.int64)
    return merged_s, merged_e, before


def covered_below(cover, x):
    """Bases of the union that lie below each coordinate in x."""
    starts, ends, before = cover
    if not len(starts):
        return np.zeros(len(x), dtype=np.int64)
    j = np.searchsorted(starts, x, side='right') - 1
    inside = np.clip(np.asarray(x) - starts[np.maximum(j, 0)], 0, (ends - starts)[np.maximum(j, 0)])
    return np.where(j >= 0, before[np.maximum(j, 0)] + inside, 0)


def overlap_bases(bins, covers):
    """Bases of each bin that lie in the reference union of each name: a frame (bins x names)."""
    out = pd.DataFrame(0, index=bins.index, columns=list(covers))
    keys = bins['chrom'].map(_key)
    for name, per_chrom in covers.items():
        for chrom, cover in per_chrom.items():
            rows = np.flatnonzero(keys.to_numpy() == chrom)
            if rows.size:
                starts, ends = bins['start'].to_numpy()[rows], bins['end'].to_numpy()[rows]
                out.iloc[rows, out.columns.get_loc(name)] = covered_below(cover, ends) - covered_below(cover, starts)
    return out


def reference_covers(reference):
    """{name: {chromosome key: coverage}} of a reference partition's name column."""
    frame = reference.dropna(subset=['name']).assign(key=lambda f: f['chrom'].map(_key), name=lambda f: f['name'].astype(str))
    return {name: {chrom: union_coverage(g['start'].to_numpy(np.int64), g['end'].to_numpy(np.int64))
                   for chrom, g in part.groupby('key')}
            for name, part in frame.groupby('name', sort=True)}


def names(bins, reference):
    """Per class: the best-overlap reference name and its Jaccard score (bases), the runner-up, and a status."""
    classes = sorted(bins['state'].unique())
    if reference is None:
        return pd.DataFrame({'class': classes, 'name': '', 'jaccard': np.nan, 'overlap_bp': np.nan, 'runner_up': '',
                             'runner_up_jaccard': np.nan, 'name_status': 'no_reference'})
    if not set(reference['chrom'].map(_key)) & set(bins['chrom'].map(_key)):
        raise ValueError(f'The reference partition shares no chromosome with the classes. Reference: '
                         f'{sorted(set(reference.chrom.astype(str)))[:10]}. Classes: {sorted(set(bins.chrom.astype(str)))[:10]}. '
                         'Check the assembly.')
    covers = reference_covers(reference)
    shared = overlap_bases(bins, covers)                 # bases of each bin in each reference name
    width = (bins['end'] - bins['start']).to_numpy()
    in_universe = shared.sum(axis=0)                      # each name's bases inside the bins this partition covers
    rows = []
    for label in classes:
        member = (bins['state'] == label).to_numpy()
        size = int(width[member].sum())
        overlap = shared[member].sum(axis=0)
        union = size + in_universe - overlap
        score = (overlap / union.where(union > 0)).fillna(0.0)
        # greatest score first; a tie goes to the name that sorts first
        order = sorted(score.index, key=lambda n: (-score[n], n))
        best = order[0] if order else ''
        second = order[1] if len(order) > 1 else ''
        # library choice: no field source found for naming by any overlap; jaccard, overlap_bp, runner_up and its jaccard are printed beside the name [A280]
        rows.append({'class': label, 'name': best if score.get(best, 0) > 0 else '',
                     'jaccard': float(score[best]) if order else np.nan,
                     'overlap_bp': int(overlap[best]) if order else np.nan,
                     'runner_up': second if order and len(order) > 1 and score[second] > 0 else '',
                     'runner_up_jaccard': float(score[second]) if len(order) > 1 else np.nan,
                     'name_status': 'named' if order and score[best] > 0 else 'no_overlap'})
    table = pd.DataFrame(rows)
    taken = table.loc[table['name_status'].eq('named')].groupby('name')['class'].transform('size')
    table.loc[taken[taken > 1].index, 'name_status'] = 'shared_name'
    return table


def run(ctx, inputs, params):
    bins = read_table(inputs['bins'][0].path)[0]
    segments = read_table(inputs['segments'][0].path)[0]
    bins = bins.assign(chrom=bins['chrom'].astype(str))
    if not len(bins):
        raise ValueError('the partition has no bins to map')
    sample = bins['sample'].iloc[0]
    condition = bins['condition'].iloc[0] if 'condition' in bins else None
    e1 = e1_by_bin(inputs.get('e1') or [])
    reference = None
    if inputs.get('reference'):
        table = class_intervals(inputs['reference'][0], 'name')
        reference = table.assign(name=table['interval_class'])
    table = sides(bins, e1).merge(names(bins, reference), on='class', how='left')
    table.insert(0, 'condition', condition)
    table.insert(0, 'sample', sample)
    table = table[COLUMNS]
    named = table.set_index('class')['name'].where(table.set_index('class')['name'].ne(''))
    labelled = segments.assign(**{'class': segments['name']})
    labelled['name'] = [named.get(c) if isinstance(named.get(c), str) else c for c in labelled['class']]
    facts = {'sample': sample, 'condition': condition}
    folder = 'result/subcompartments/sample-' + quote(str(sample), safe='')       # as trans_gaussian_hmm: one folder per sample, tables merged at delivery
    return outputs(
        {'mapping': write_table(ctx, f'{folder}/mapping.parquet', table, dict(facts, side_basis=SIDE_BASIS), tsv=True),
         'class_segments': write_table(ctx, f'{folder}/class_segments.parquet', labelled, facts, tsv=True)},
        facts={'mapping': facts, 'class_segments': facts},
        stats={'n_classes': int(len(table)), 'n_named': int(table['name_status'].isin(['named', 'shared_name']).sum()),
               'effective_params': {'reference': bool(reference is not None), 'e1': e1 is not None}})

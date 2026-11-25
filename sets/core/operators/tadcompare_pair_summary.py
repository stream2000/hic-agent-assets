"""TADCompare boundary classes summarised over donor pairs: the share of each class in every pair, the median and spread of
that share over the pairs, and how many pairs give each boundary the same class.

Input: the per-pair TADCompare boundary rows (tadcompare_pairs: one row per boundary of each pair, the package's own Type) and
the pair design (tadcompare_pair_design). One comparison is one (control condition, compared condition); its pairs are the
`paired` rows of the design.

- pair_type_counts: for every pair, the rows of each class (level `type`, the package's Type, kept apart: Strength Change is
  never counted with the position classes) and of each group (level `group`: stable = Non-Differential, changed = the five
  other classes, position_change = Complex, Merge, Shifted, Split, strength_change = Strength Change; the grouping of
  Ge et al. 2021 Fig. 3a). share = Count / n_boundaries, n_boundaries all the rows of the pair, one row per boundary the package
  returned, an unclassified row (the package's NA) included. A class a pair does not hold has Count 0 and share 0. A Shifted
  boundary is two rows, as the package returns it (its own count plot halves them).
- pair_type_summary: per comparison, level and class, the median, minimum, maximum, quartiles (linear interpolation) and mean of
  the share over the pairs, and the median count. n_pairs is the number of pairs with at least one boundary. A comparison
  with no paired design has one row per class with no number and the reason.
- boundary_consistency: per boundary (chrom, Boundary: the bin the package names, matched exactly across pairs), in how many
  pairs it is returned (n_pairs_called), its most common class (modal_class, ties to the first class alphabetically, modal_tied
  says so), and in how many pairs it has that class (n_pairs_modal).
- consistency_summary: boundaries counted by n_pairs_same_class, for all boundaries (modal_class `all`) and for each modal class."""
import numpy as np
import pandas as pd

from ._common import outputs, write_table

CLASSES = ['Non-Differential', 'Strength Change', 'Complex', 'Merge', 'Shifted', 'Split']
UNCLASSIFIED = 'unclassified'
GROUPS = {'stable': ['Non-Differential'], 'changed': ['Strength Change', 'Complex', 'Merge', 'Shifted', 'Split'],
          'position_change': ['Complex', 'Merge', 'Shifted', 'Split'], 'strength_change': ['Strength Change']}
COUNT_COLUMNS = ['condition_a', 'condition_b', 'pair', 'sample_a', 'sample_b', 'level', 'class', 'Count', 'share', 'n_boundaries']
SUMMARY_COLUMNS = ['condition_a', 'condition_b', 'level', 'class', 'n_pairs', 'n_pairs_designed', 'median_share', 'share_min',
                   'share_max', 'share_q1', 'share_q3', 'mean_share', 'median_count', 'reason']
BOUNDARY_COLUMNS = ['condition_a', 'condition_b', 'chrom', 'Boundary', 'n_pairs', 'n_pairs_called', 'modal_class', 'n_pairs_modal',
                    'modal_tied', 'same_class_in_every_pair', 'class_counts']
CONSISTENCY_COLUMNS = ['condition_a', 'condition_b', 'modal_class', 'n_pairs', 'n_pairs_same_class', 'same_class_in_every_pair',
                       'n_boundaries', 'n_boundaries_of_class', 'share_of_class']


def read_strings(path):
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def class_of(types):
    return types.where(types != '', UNCLASSIFIED)


def class_names(observed_unclassified):
    return CLASSES + ([UNCLASSIFIED] if observed_unclassified else [])


def pair_counts(frame, pair_row, with_unclassified):
    """Level type and level group rows of one pair: frame holds the pair's boundary rows."""
    classes = class_of(frame['Type']) if len(frame) else pd.Series([], dtype=str)
    n = int(len(frame))
    counts = {c: int((classes == c).sum()) for c in class_names(with_unclassified)}
    rows = [('type', c, k) for c, k in counts.items()]
    rows += [('group', g, sum(counts[c] for c in members)) for g, members in GROUPS.items()]
    if with_unclassified:
        rows.append(('group', UNCLASSIFIED, counts[UNCLASSIFIED]))
    return [dict(condition_a=pair_row['condition_a'], condition_b=pair_row['condition_b'], pair=pair_row['pair'],
                 sample_a=pair_row['sample_a'], sample_b=pair_row['sample_b'], level=level, **{'class': name}, Count=k,
                 share=(k / n if n else np.nan), n_boundaries=n) for level, name, k in rows]


def across_pairs(part):
    """The per-pair shares of one comparison's class (a column of finite shares) as summary numbers."""
    share = part['share'].astype(float).to_numpy()
    share = share[np.isfinite(share)]
    count = part.loc[part['share'].astype(float).notna(), 'Count'].astype(float).to_numpy()
    if not len(share):
        return dict(n_pairs=0, median_share=np.nan, share_min=np.nan, share_max=np.nan, share_q1=np.nan, share_q3=np.nan,
                    mean_share=np.nan, median_count=np.nan)
    return dict(n_pairs=int(len(share)), median_share=float(np.median(share)), share_min=float(share.min()),
                share_max=float(share.max()), share_q1=float(np.percentile(share, 25)), share_q3=float(np.percentile(share, 75)),
                mean_share=float(share.mean()), median_count=float(np.median(count)))


def boundary_rows(frame, comparison, n_pairs):
    """Per boundary of one comparison: pairs it is returned in and the pairs that give it its most common class."""
    a, b = comparison
    if not len(frame):
        return []
    keyed = frame.assign(klass=class_of(frame['Type']), Boundary=frame['Boundary'].astype(float).astype('int64'))
    out = []
    for (chrom, boundary), part in keyed.groupby(['chrom', 'Boundary'], sort=True):
        counts = part['klass'].value_counts()
        top = counts[counts == counts.max()].index.sort_values()
        modal = top[0]
        out.append(dict(condition_a=a, condition_b=b, chrom=chrom, Boundary=int(boundary), n_pairs=n_pairs,
                        n_pairs_called=int(part['pair'].nunique()), modal_class=modal, n_pairs_modal=int(counts.max()),
                        modal_tied='yes' if len(top) > 1 else 'no',
                        same_class_in_every_pair='yes' if int(counts.max()) == n_pairs else 'no',
                        class_counts=';'.join(f'{c}:{int(counts[c])}' for c in sorted(counts.index))))
    return out


def consistency_rows(boundaries):
    rows = []
    for (a, b), part in boundaries.groupby(['condition_a', 'condition_b'], sort=False):
        n_pairs = int(part['n_pairs'].iloc[0])
        for modal in ['all'] + sorted(part['modal_class'].unique()):
            sub = part if modal == 'all' else part[part['modal_class'] == modal]
            for k in range(1, n_pairs + 1):
                n = int((sub['n_pairs_modal'] == k).sum())
                rows.append(dict(condition_a=a, condition_b=b, modal_class=modal, n_pairs=n_pairs, n_pairs_same_class=k,
                                 same_class_in_every_pair='yes' if k == n_pairs else 'no', n_boundaries=n,
                                 n_boundaries_of_class=int(len(sub)), share_of_class=n / len(sub)))
    return rows


def summarise(boundaries, design):
    """The four tables from the per-pair boundary rows and the design (both read as strings)."""
    with_unclassified = bool(len(boundaries)) and bool((boundaries['Type'] == '').any())
    counts, summary, boundary = [], [], []
    for (a, b), comparison in design.groupby(['condition_a', 'condition_b'], sort=False):
        paired = comparison[comparison['status'] == 'paired']
        n_designed = int(len(paired))
        if not n_designed:
            reason = ('per-pair route not run: ' + (comparison['reason'].iloc[0] or 'no declared pairs')
                      + '; the pooled-condition result is the only reading of this comparison')
            names = [('type', c) for c in class_names(False)] + [('group', g) for g in GROUPS]
            summary += [dict(condition_a=a, condition_b=b, level=level, **{'class': name}, n_pairs=0, n_pairs_designed=0,
                             median_share=np.nan, share_min=np.nan, share_max=np.nan, share_q1=np.nan, share_q3=np.nan,
                             mean_share=np.nan, median_count=np.nan, reason=reason) for level, name in names]
            continue
        rows = []
        for _, pair in paired.iterrows():
            rows += pair_counts(boundaries[boundaries['pair'] == pair['pair']], pair, with_unclassified)
        counts += rows
        table = pd.DataFrame(rows)
        for (level, name), part in table.groupby(['level', 'class'], sort=False):
            numbers = across_pairs(part)
            reason = ''
            if numbers['n_pairs'] == 1:
                reason = 'one donor pair: the median is that pair and there is no spread over pairs'
            elif numbers['n_pairs'] < n_designed:
                reason = f"{n_designed - numbers['n_pairs']} of {n_designed} pairs returned no boundary and have no share"
            summary.append(dict(condition_a=a, condition_b=b, level=level, **{'class': name}, n_pairs_designed=n_designed,
                                reason=reason, **numbers))
        used = boundaries[boundaries['pair'].isin(paired['pair'])]
        boundary += boundary_rows(used, (a, b), n_designed)
    counts = pd.DataFrame(counts, columns=COUNT_COLUMNS)
    summary = pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
    boundary = pd.DataFrame(boundary, columns=BOUNDARY_COLUMNS)
    consistency = pd.DataFrame(consistency_rows(boundary) if len(boundary) else [], columns=CONSISTENCY_COLUMNS)
    return counts, summary, boundary, consistency


def run(ctx, inputs, params):
    boundaries = read_strings(inputs['boundaries'][0].path)
    design = read_strings(inputs['design'][0].path)
    counts, summary, boundary, consistency = summarise(boundaries, design)
    folder = 'result/tadcompare/'
    paths = {name: write_table(ctx, f'{folder}{name}.parquet', table, {}, tsv=True)
             for name, table in (('pair_type_counts', counts), ('pair_type_summary', summary),
                                 ('boundary_consistency', boundary), ('consistency_summary', consistency))}
    return outputs({'shares': paths['pair_type_counts'], 'summary': paths['pair_type_summary'],
                    'consistency': paths['boundary_consistency'], 'consistency_summary': paths['consistency_summary']},
                   stats={'n_pairs': int((design['status'] == 'paired').sum()), 'n_boundaries': int(len(boundary))})

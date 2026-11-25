"""The block of chromosomes that contact each other more than the rest (Lieberman-Aiden et al. 2009 Fig. 2B), from the pairs
table of chromosome_pair_contacts (a table step: no pixels are read).

Per sample: the chromosome x chromosome observed / expected matrix is clustered (average linkage on -log2 O/E, so pairs
that contact each other more than expected are close; the merge order of average linkage does not change when a constant is
added to every distance, so the distance is shifted to be non-negative). The block reported is the node of that tree with
the largest ratio  (mean O/E inside the node) / (mean O/E of the pairs with exactly one chromosome in the node),  among the
nodes of at least `min_block_size` chromosomes and at most `max_block_share` of those analysed (the root has no outside).

Two nulls, B draws each, one seed:
  label permutation: B random sets of the same number of chromosomes, the same ratio. It asks whether this set is unusual
    for its size; it does NOT account for the set having been picked from the tree (the best of many nodes), so it is the
    optimistic one.
  selection included: the observed O/E values are shuffled over the chromosome pairs, the shuffled matrix is clustered and
    its best node chosen by the same rule, and that best ratio is the null value. It asks whether a block this strong is
    found in a matrix with no pair structure. It also drops each chromosome's own propensity, so it answers "is there
    block structure", not "is it larger than chromosome size predicts".
p = (1 + #{null >= observed}) / (1 + B), never below 1 / (B + 1)."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from ._common import outputs, read_table, short_of, write_table

FOLDER = 'result/chromosome_pairs'
BLOCK_COLUMNS = ['sample', 'condition', 'n_chroms', 'n_block', 'block_chroms', 'mean_oe_within', 'mean_oe_between', 'oe_ratio',
                 'null_mean_label', 'p_label', 'null_mean_selected', 'p_selected', 'p_floor', 'B', 'seed', 'min_block_size',
                 'max_block_share', 'selected_by', 'n', 'min_n', 'not_evaluable']
MEMBER_COLUMNS = ['sample', 'condition', 'chrom', 'in_block']
SELECTED_BY = ('the node of the average-linkage tree of -log2 O/E with the largest ratio of its mean O/E inside to its mean '
               'O/E of the pairs with one chromosome inside, among nodes of min_block_size to max_block_share of the chromosomes')


def matrix_of(frame):
    """(chromosomes in order of appearance, symmetric O/E matrix with a NaN diagonal) of one sample's pairs."""
    chroms = list(dict.fromkeys([*frame['chrom1'], *frame['chrom2']]))
    index = {c: i for i, c in enumerate(chroms)}
    m = np.full((len(chroms), len(chroms)), np.nan)
    for a, b, v in zip(frame['chrom1'], frame['chrom2'], frame['oe']):
        m[index[a], index[b]] = m[index[b], index[a]] = v
    return chroms, m


def tree_nodes(oe):
    """The member sets (index arrays) of every node of the average-linkage tree of -log2 O/E, leaves and root excluded."""
    n = len(oe)
    log2 = np.log2(oe)
    off = ~np.eye(n, dtype=bool)
    distance = np.where(off, log2[off].max() - log2, 0.0)
    z = linkage(squareform(distance, checks=False), method='average')
    members = [np.array([i]) for i in range(n)]
    nodes = []
    for a, b, *_ in z:
        members.append(np.concatenate([members[int(a)], members[int(b)]]))
        nodes.append(members[-1])
    return nodes[:-1]


def ratio(oe, inside):
    """Mean O/E inside the set over the mean O/E of the pairs with exactly one chromosome inside it."""
    mask = np.zeros(len(oe), dtype=bool)
    mask[inside] = True
    within = oe[np.ix_(mask, mask)][~np.eye(mask.sum(), dtype=bool)].mean()
    between = oe[np.ix_(mask, ~mask)].mean()
    return within / between, within, between


def best_node(oe, lo, hi):
    """(ratio, within, between, members) of the eligible node with the largest ratio, or None when no node has lo..hi members."""
    best = None
    for node in (n for n in tree_nodes(oe) if lo <= len(n) <= hi):
        r, w, b = ratio(oe, node)
        if best is None or r > best[0]:
            best = (r, w, b, node)
    return best


def p_value(null, observed):
    return (1 + int((null >= observed).sum())) / (1 + len(null))


def one_sample(frame, p):
    """The row of blocks.tsv and the membership rows of one sample's pairs."""
    chroms, oe = matrix_of(frame)
    n = len(chroms)
    lo, hi = p['min_block_size'], int(np.floor(n * p['max_block_share']))
    row = dict(n_chroms=n, n_block=0, block_chroms='', B=p['B'], seed=p['seed'], p_floor=1 / (p['B'] + 1),
               min_block_size=lo, max_block_share=p['max_block_share'], selected_by=SELECTED_BY, n=n)
    short = short_of(n, 2 * lo, 'chromosomes', f'a block of {lo} or more chromosomes against the others (at least twice the block)')
    if not short and not (oe[~np.eye(n, dtype=bool)] > 0).all():
        short = dict(n=n, min_n=2 * lo, not_evaluable='some chromosome pair has no observed / expected, or an O/E of 0 (no contacts '
                     'between them, log2 undefined): no matrix to cluster')
    best = None if short else best_node(oe, lo, hi)
    if not short and best is None:
        short = dict(n=n, min_n=2 * lo, not_evaluable=f'no node of the tree holds {lo} to {hi} chromosomes')
    if short:
        return {**row, **short}, []
    r, within, between, inside = best
    rng = np.random.default_rng(p['seed'])
    m = len(inside)
    label = np.empty(p['B'])
    for k in range(p['B']):
        label[k] = ratio(oe, rng.choice(n, m, replace=False))[0]
    upper = np.triu_indices(n, 1)
    values = oe[upper]
    selected = np.empty(p['B'])
    for k in range(p['B']):
        shuffled = np.zeros_like(oe)
        shuffled[upper] = rng.permutation(values)
        shuffled = shuffled + shuffled.T
        np.fill_diagonal(shuffled, np.nan)
        found = best_node(shuffled, lo, hi)
        selected[k] = found[0] if found else np.nan
    selected = selected[np.isfinite(selected)]
    names = [chroms[i] for i in sorted(inside)]
    row.update(n_block=m, block_chroms=','.join(names), mean_oe_within=within, mean_oe_between=between, oe_ratio=r,
               null_mean_label=label.mean(), p_label=p_value(label, r), null_mean_selected=selected.mean() if len(selected) else np.nan,
               p_selected=p_value(selected, r) if len(selected) else np.nan, min_n=2 * lo, not_evaluable='')
    return row, [dict(chrom=c, in_block=c in names) for c in chroms]


def run(ctx, inputs, params):
    frames = [read_table(obj.path)[0] for obj in inputs['pairs']]
    pairs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    rows, members = [], []
    for (sample, condition), part in pairs.groupby(['sample', 'condition'], sort=False, dropna=False):
        row, member = one_sample(part, params)
        rows.append(dict(sample=sample, condition=condition, **row))
        members += [dict(sample=sample, condition=condition, **m) for m in member]
    blocks = pd.DataFrame(rows).reindex(columns=BLOCK_COLUMNS)
    (ctx.staging / FOLDER).mkdir(parents=True, exist_ok=True)
    paths = {'blocks': write_table(ctx, f'{FOLDER}/blocks.parquet', blocks, tsv=True),
             'block_members': write_table(ctx, f'{FOLDER}/block_members.parquet',
                                          pd.DataFrame(members, columns=MEMBER_COLUMNS), tsv=True)}
    (ctx.staging / FOLDER / 'README_blocks.md').write_text(
        'blocks.tsv: per sample, the block of chromosomes whose pair O/E (pairs.tsv) is highest inside against the pairs with one '
        'chromosome inside (oe_ratio), picked as ' + SELECTED_BY + '. One map, one block: descriptive, with no interval. p_label '
        'asks whether a set of that size is unusual (it ignores that the set was picked from the tree, so it is the optimistic '
        'one); p_selected shuffles the pair O/E values, clusters again and picks the best block by the same rule, so the pick '
        f'is inside the null. B = {params["B"]}, seed {params["seed"]}.\n')
    return outputs(paths, stats={'samples': len(rows), 'evaluated': int(blocks['not_evaluable'].eq('').sum())})

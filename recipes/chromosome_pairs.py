"""chromosome_pair_enrichment: observed / expected raw contacts between every two chromosomes of one map
(Lieberman-Aiden et al. 2009 Fig. 2B) and the block of chromosomes that contact each other most.

Inputs: map. Params: resolution (binding only), chroms, expected, B, seed, min_block_size, max_block_share,
bootstrap_block_bp, bootstrap_draws.

Raw counts are summed over every pixel of the coarsest layer of the same file (an .mcool; the sums are the same at every
layer), or of the map as given. Over the chromosomes in scope, T_i = trans contacts with one end on i, N = all trans
contacts, expected E_ij = T_i T_j / 2N (product) or the quasi-independence fit of the trans margins; oe = observed / E.
Block: average-linkage tree of -log2 O/E, the node with the largest mean O/E inside over mean O/E of the pairs with one
chromosome inside, with a label-permutation and a selection-included null (B draws, seed). Core set
chromosome_pair_contacts and chromosome_pair_blocks, logic unchanged.

In-map uncertainty of each pair O/E: a genomic block bootstrap (Kuensch 1989; Bickel et al. 2010 for
genome-wide statistics). Every chromosome is cut into blocks of bootstrap_block_bp; in each of bootstrap_draws replicates
the blocks get Bayesian bootstrap weights within their chromosome (Rubin 1981) and the observed contacts, margins and
expected are recomputed. pairs.tsv gains the 95% percentile interval, the SE of log2 O/E, one-sided p for O/E > 1 and
O/E < 1 (Efron & Tibshirani 1993), BH q, and the SE a per-read Poisson count would give. The group boundary is
checked at half and twice the main block size.

Outputs: pairs.tsv, chromosomes.tsv, blocks.tsv, block_members.tsv, summary.tsv."""
import numpy as np
import pandas as pd

import _trans as T
from _hic import Timer, read_job, select_chroms, write_result
from _stats import bh

PAIR_COLUMNS = ['chrom1', 'chrom2', 'observed', 'trans1', 'trans2', 'trans_total', 'expected', 'oe', 'log2_oe']


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    if p['expected'] not in (T.PRODUCT, T.QUASI_INDEPENDENCE):
        raise ValueError(f"expected is '{T.PRODUCT}' or '{T.QUASI_INDEPENDENCE}', got {p['expected']!r}")
    clr, read_uri = T.coarsest(job['inputs']['map'])
    names, full = T.chromosome_counts(clr)
    scope = list(names) if p['chroms'] == 'all' else select_chroms(clr, p['chroms'])
    if len(scope) < 2:
        raise ValueError(f'contacts between chromosomes need at least two chromosomes; chroms gives {scope}')
    idx = [names.index(c) for c in scope]
    matrix = full[np.ix_(idx, idx)]
    rows = T.enrichment(matrix, scope, p['expected'])
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    other = T.QUASI_INDEPENDENCE if p['expected'] == T.PRODUCT else T.PRODUCT
    other_rows = T.enrichment(matrix, scope, other)
    pairs['other_expected'] = other
    pairs['oe_other_expected'] = [r['oe'] for r in other_rows]
    chroms = pd.DataFrame({'chrom': scope, 'trans': [T.as_number(n, matrix.dtype.kind == 'f')
                                                    for n in (matrix.sum(axis=1) - matrix.diagonal())]})
    chroms['top_partner_oe'] = [_top(pairs, c, 'oe') for c in scope]
    block_params = {'B': int(p['B']), 'seed': int(p['seed']), 'min_block_size': int(p['min_block_size']),
                    'max_block_share': float(p['max_block_share'])}
    block, members = T.one_sample(pairs, block_params)
    block_chroms = str(block.get('block_chroms') or '')
    block_bp = int(p['bootstrap_block_bp'])
    boot_facts, replicates = bootstrap(clr_blocks(job['inputs']['map'], block_bp), scope, pairs, p, block_chroms)
    blocks = pd.DataFrame([block]).reindex(columns=T.BLOCK_COLUMNS)
    ranking = block_ranking(pairs, scope, block_chroms)
    low, high, boundary = read_block(ranking, replicates.get(block_bp))
    chroms['oe_with_block'] = ranking['values']
    chroms['oe_with_block_low'] = low
    chroms['oe_with_block_high'] = high
    group = group_facts(ranking, low, high, boundary, replicates, block_bp)
    members = pd.DataFrame(members, columns=['chrom', 'in_block'])
    summary = dict(n_chroms=len(scope), trans_total=pairs.trans_total.iloc[0],
                   median_oe=float(pairs.oe.median()),
                   median_se_ratio=float(pairs.se_ratio.median()) if 'se_ratio' in pairs else np.nan)
    # the block reading (min_block_size, max_block_share: library constants) is in blocks.tsv only
    tables = {}
    for name, frame in [('pairs', pairs), ('chromosomes', chroms), ('blocks', blocks), ('block_members', members),
                        ('summary', pd.DataFrame([summary]))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes = []
    if boot_facts.get('draws'):
        notes.append(f"Each pair O/E has a 95% interval and one-sided p from {boot_facts['draws']} genomic block "
                     f"bootstrap draws ({boot_facts['block_bp'] / 1e6:g} Mb blocks reweighted within chromosomes, the expected "
                     "model refitted in every draw); q_enriched and q_depleted are Benjamini-Hochberg q over the "
                     f"{len(rows)} pairs. "
                     "A per-read Poisson test overstates certainty: contacts of nearby loci are correlated (overdispersed "
                     f"counts), and the bootstrap SE of log2 O/E is a median {boot_facts['median_se_ratio']:.3g} times the "
                     "per-read Poisson SE (se_ratio).")
    if boot_facts.get('note'):
        notes.append(boot_facts['note'])
    if matrix.dtype.kind == 'f':
        notes.append(T.FLOAT_PIXELS)
    if block.get('not_evaluable'):
        notes.append(f'no chromosome block: {block["not_evaluable"]}')
    left_out = [c for c in names if c not in scope]
    facts = dict(read=f'{read_uri} ({clr.binsize} bp)', chroms=scope, chroms_left_out=left_out, expected=p['expected'],
                 on_these_data=group,
                 counts='raw counts summed over every pixel of that layer (no balancing; the sums do not depend on the '
                        'resolution)', block=dict(block_params, selected_by=T.SELECTED_BY), bootstrap=boot_facts, seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


def block_ranking(pairs, chroms, block_chroms):
    """Mean O/E with the fixed block, and the two neighbours at the largest step down to 1."""
    block = block_chroms.split(',') if block_chroms else []
    positions = {chrom: i for i, chrom in enumerate(chroms)}
    partners = [[] for _ in chroms]
    for i, (a, b) in enumerate(zip(pairs.chrom1, pairs.chrom2)):
        if a in block:
            partners[positions[b]].append(i)
        if b in block:
            partners[positions[a]].append(i)
    values = means_with_block(pairs.oe.to_numpy(float), partners)
    rank = sorted(((v, i) for i, (c, v) in enumerate(zip(chroms, values)) if c not in block and np.isfinite(v) and v > 1),
                  reverse=True)
    steps = np.array([v for v, _ in rank] + [1.0])
    cut = int(np.argmax(-np.diff(steps))) if rank else None
    return dict(chroms=chroms, block=block, partners=partners, values=values, rank=rank, steps=steps, cut=cut)


def means_with_block(values, partners):
    means = np.full((*values.shape[:-1], len(partners)), np.nan)
    for i, indices in enumerate(partners):
        if indices:
            selected = values[..., indices]
            count = np.isfinite(selected).sum(axis=-1)
            means[..., i] = np.divide(np.nansum(selected, axis=-1), count, out=np.full(count.shape, np.nan),
                                      where=count > 0)
    return means


def read_block(ranking, replicates):
    """Intervals of means with the fixed block, and the paired interval of the largest step."""
    empty = np.full(len(ranking['chroms']), np.nan)
    if replicates is None or not len(replicates) or not ranking['block']:
        return empty, empty, None
    draws = means_with_block(replicates, ranking['partners'])
    low, high = np.nanquantile(draws, [0.025, 0.975], axis=0)
    cut, rank = ranking['cut'], ranking['rank']
    if cut is None:
        return low, high, None
    below = draws[:, rank[cut + 1][1]] if cut + 1 < len(rank) else 1.0
    gap = draws[:, rank[cut][1]] - below
    gap = gap[np.isfinite(gap)]
    return low, high, tuple(np.quantile(gap, [0.025, 0.975])) if len(gap) else None


def group_facts(ranking, low, high, boundary, replicates, block_bp):
    block, chroms, rank, cut = (ranking[k] for k in ('block', 'chroms', 'rank', 'cut'))
    if not block:
        return []
    head = f'the block {", ".join(block)}'
    if cut is None:
        return [f"{head} is the group on this map. Every other chromosome's mean O/E with it is at or below 1 "
                "or unavailable (the oe_with_block line)."]
    included = ', '.join(chroms[i] for _, i in rank[:cut + 1])
    after = chroms[rank[cut][1]]
    gap = ranking['steps'][cut] - ranking['steps'][cut + 1]
    where = f'the largest step down to 1 is {gap:.2f}, after {after}'
    lines = []
    if boundary is None:
        lines.append(f'{head}. {where}. The bootstrap interval of the step is unavailable.')
    elif boundary[0] > 0:
        lines.append(f'{head} with {included} is the group on this map. {where} '
                     f'(95% interval {boundary[0]:.2f} to {boundary[1]:.2f}).')
    else:
        lines.append(f'{head}. No boundary in the ranking. {where} '
                     f'(95% interval {boundary[0]:.2f} to {boundary[1]:.2f}) and its interval reaches 0.')
    if len(replicates) > 1:
        boundaries = {size: boundary if size == block_bp else read_block(ranking, draws)[2]
                      for size, draws in replicates.items()}
        calls = {size: interval[0] > 0 if interval is not None else None
                 for size, interval in boundaries.items()}
        if len(set(calls.values())) > 1:
            states = []
            for size, interval in sorted(boundaries.items()):
                state = (f'boundary after {after}, includes {included}' if calls[size] else
                         'no boundary' if interval is not None else 'boundary interval unavailable')
                if interval is not None:
                    state += f' (95% interval {interval[0]:.2f} to {interval[1]:.2f})'
                states.append(f'{size / 1e6:g} Mb {state}')
            lines.append('Group boundary by block length — ' + '. '.join(states) + '.')
    above, reaches = [], []
    for v, i in rank:
        if low[i] > 1:
            above.append(f'{chroms[i]} {v:.2f}')
        elif low[i] <= 1 <= high[i]:
            reaches.append(f'{chroms[i]} {v:.2f}')
    if above:
        lines.append('Interval above 1 — ' + ', '.join(above) + '.')
    if reaches:
        lines.append('Interval reaches 1 — ' + ', '.join(reaches) + '. Preference above 1 is unresolved.')
    if not above and not reaches:
        lines.append('Point estimates above 1 — ' + ', '.join(f'{chroms[i]} {v:.2f}' for v, i in rank) + '.')
    return lines


def _top(pairs, chrom, column):
    """The partner of `chrom` with the largest `column` (ties: the first in chromosome order)."""
    incident = pairs.loc[pairs.chrom1.eq(chrom) | pairs.chrom2.eq(chrom)]
    if not len(incident) or not np.isfinite(incident[column]).any():
        return ''
    row = incident.loc[incident[column].idxmax()]
    return row.chrom2 if row.chrom1 == chrom else row.chrom1


def clr_blocks(uri, block_bp):
    """(cooler, URI) for the block sums: the coarsest layer of the same .mcool whose bins are at most half the block,
    else the map as given."""
    import cooler

    path = uri.split('::', 1)[0]
    try:
        layers = [g for g in cooler.fileops.list_coolers(path) if g.startswith('/resolutions/')]
    except Exception:
        layers = []
    fine = [g for g in layers if int(g.rsplit('/', 1)[1]) <= block_bp // 2]
    if not fine:
        return cooler.Cooler(uri), uri
    chosen = f"{path}::{max(fine, key=lambda g: int(g.rsplit('/', 1)[1]))}"
    return cooler.Cooler(chosen), chosen


def bootstrap(read, scope, pairs, p, block_chroms):
    """Add the block-bootstrap columns to `pairs` (in place) and return the facts."""
    draws, block_bp = int(p['bootstrap_draws']), int(p['bootstrap_block_bp'])
    if draws <= 0 or not len(pairs):
        return {'draws': 0}, {}
    clr, uri = read
    facts = {'draws': draws, 'block_bp': block_bp, 'read': f'{uri} ({clr.binsize} bp)', 'seed': int(p['seed']),
             'weights': 'Bayesian bootstrap (flat Dirichlet) over the blocks of each chromosome'}
    if clr.binsize and clr.binsize > block_bp // 2:
        facts['note'] = (f'The bootstrap read {clr.binsize} bp bins, more than half the {block_bp / 1e6:g} Mb block: '
                         'blocks hold few bins.')
    upper = np.triu_indices(len(scope), 1)
    chrom_of_block, matrix = T.block_counts(clr, scope, block_bp)
    sums = T._chrom_sums(matrix, chrom_of_block, len(scope))[upper]
    if not np.allclose(sums, pairs.observed.to_numpy(float), rtol=1e-9, atol=0):
        raise ValueError('block sums do not reproduce the observed pair contacts')
    n_blocks = np.bincount(chrom_of_block, minlength=len(scope)).tolist()
    facts['blocks_per_chromosome'] = dict(zip(scope, n_blocks))
    one_block = [chrom for chrom, n in zip(scope, n_blocks) if n == 1]
    if one_block:
        facts['note'] = ' '.join(filter(None, [facts.get('note'), f"One block on {', '.join(one_block)}. "
                                              "Those chromosomes contribute no within-chromosome block variation."]))
    primary = T.pair_bootstrap(matrix, chrom_of_block, len(scope), p['expected'], draws, int(p['seed']))
    columns, finite = T.bootstrap_columns(pairs.oe.to_numpy(float), primary)
    for name in columns:
        pairs[name] = columns[name].to_numpy()
    other = T.pair_bootstrap(matrix, chrom_of_block, len(scope), pairs.other_expected.iloc[0], draws, int(p['seed']))
    other_columns, _ = T.bootstrap_columns(pairs.oe_other_expected.to_numpy(float), other)
    pairs['oe_other_expected_low'] = other_columns['oe_low'].to_numpy()
    pairs['oe_other_expected_high'] = other_columns['oe_high'].to_numpy()
    pairs['q_enriched'] = np.asarray(bh(pairs.p_enriched.to_numpy(float))['q'], dtype=float)
    pairs['q_depleted'] = np.asarray(bh(pairs.p_depleted.to_numpy(float))['q'], dtype=float)
    facts['fdr'] = 'Benjamini-Hochberg 1995 over the pairs, separately for p_enriched and p_depleted'
    pairs['bootstrap_draws'] = finite
    facts['failed_draws'] = int(draws - finite.min()) if len(finite) else 0
    replicates = {block_bp: primary}
    if block_chroms:
        for size in sorted({max(1, block_bp // 2), block_bp * 2} - {block_bp}):
            labels, counts = T.block_counts(clr, scope, size)
            replicates[size] = T.pair_bootstrap(counts, labels, len(scope), p['expected'], draws, int(p['seed']))
    with np.errstate(divide='ignore'):
        pairs['poisson_log2_se'] = 1 / (np.log(2) * np.sqrt(pairs.observed.to_numpy(float)))
    pairs['se_ratio'] = pairs.log2_oe_se / pairs.poisson_log2_se
    facts['median_se_ratio'] = float(pairs.se_ratio.median())
    return facts, replicates


if __name__ == '__main__':
    main()

"""chromosome_pair_enrichment: observed / expected raw contacts between every two chromosomes of one map
(Lieberman-Aiden et al. 2009 Fig. 2B), each chromosome's trans fraction, and the block of chromosomes that contact each
other most.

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
O/E < 1 (Efron & Tibshirani 1993), BH q for O/E > 1, p at half and at twice the block size, and the SE a per-read
Poisson count would give. Reads near each other on a chromosome are not independent, so the per-read SE is smaller.

Beside the O/E, each pair's trans_probability (contacts over length1 x length2, as cis_trans_probability) and each
chromosome's top partner by either: the two rank a chromosome's partners differently.

Outputs: pairs.tsv, chromosomes.tsv, blocks.tsv, block_members.tsv, summary.tsv."""
import numpy as np
import pandas as pd

import _trans as T
from _hic import Timer, read_job, select_chroms, write_result
from _stats import bh

PAIR_COLUMNS = ['chrom1', 'chrom2', 'observed', 'trans1', 'trans2', 'trans_total', 'expected', 'oe', 'log2_oe']
CHROM_COLUMNS = ['chrom', 'cis', 'trans', 'total', 'trans_fraction']


def expected_basis(rows, other_rows, model):
    """The sentence of the Result line on this map: the share of the trans total the product expected sums to, how
    much higher every product O/E sits, the two medians, and which line reads the pairs against independence."""
    if not rows or not rows[0]['trans_total']:
        return ''
    product, quasi = (rows, other_rows) if model == T.PRODUCT else (other_rows, rows)
    share = sum(r['expected'] for r in product) / rows[0]['trans_total']
    med = lambda rs: float(np.nanmedian([r['oe'] for r in rs]))
    said = (f"the product expected T_i T_j / 2N sums to {100 * share:.1f}% of this map's trans contacts (short by the "
            f"sum of the squared shares of each chromosome's trans contacts, in every genome), so each product O/E sits "
            f"about {100 * (1 / share - 1):.1f}% above the quasi-independence one (median O/E {med(product):.3g} against "
            f"{med(quasi):.3g}); the quasi-independence expected matches every chromosome's trans total")
    if model == T.PRODUCT:
        return (said + '; this call asked for product, so the pairs above and below 1 against independence are read on '
                'oe_other_expected')
    return said + ', so the main line reads which pairs lie above and below 1; the product line is for comparison with figures made with it'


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
    # the same O/E under the other expected model, beside: the product expected of Lieberman-Aiden et al. 2009 falls
    # short of the trans total by the squared trans shares (sum s_i^2), so its O/E all sit above 1 by that share; the
    # quasi-independence fit matches every chromosome's trans total. The job says which line to read and why (basis)
    other = T.QUASI_INDEPENDENCE if p['expected'] == T.PRODUCT else T.PRODUCT
    other_rows = T.enrichment(matrix, scope, other)
    pairs['other_expected'] = other
    pairs['oe_other_expected'] = [r['oe'] for r in other_rows]
    basis = expected_basis(rows, other_rows, p['expected'])
    floats = matrix.dtype.kind == 'f'
    chroms = []
    for i, chrom in enumerate(scope):
        cis, trans = T.as_number(matrix[i, i], floats), T.as_number(matrix[i].sum() - matrix[i, i], floats)
        chroms.append(dict(chrom=chrom, cis=cis, trans=trans, total=cis + trans,
                           trans_fraction=trans / (cis + trans) if cis + trans else np.nan))
    chroms = pd.DataFrame(chroms, columns=CHROM_COLUMNS)
    block_params = {'B': int(p['B']), 'seed': int(p['seed']), 'min_block_size': int(p['min_block_size']),
                    'max_block_share': float(p['max_block_share'])}
    boot_facts, replicates = bootstrap(clr_blocks(job['inputs']['map'], int(p['bootstrap_block_bp'])), scope, pairs, p)
    block, members = T.one_sample(pairs, block_params)
    # the other normalization of a pair (cis_trans_probability's trans_probability): contacts per possible bp^2, an
    # equal rate for every pair; it ranks a chromosome's partners by raw contact rate, not by preference beyond T_i T_j
    sizes = {c: int(clr.chromsizes[c]) for c in scope}
    pairs['possible_bp2'] = [sizes[a] * sizes[b] for a, b in zip(pairs.chrom1, pairs.chrom2)]
    pairs['trans_probability'] = pairs.observed.to_numpy(float) / pairs.possible_bp2.to_numpy(float)
    chroms['top_partner_oe'] = [_top(pairs, c, 'oe') for c in chroms.chrom]
    chroms['top_partner_probability'] = [_top(pairs, c, 'trans_probability') for c in chroms.chrom]
    blocks = pd.DataFrame([block]).reindex(columns=T.BLOCK_COLUMNS)
    chroms['oe_with_block'], chroms['oe_with_block_low'], chroms['oe_with_block_high'], group = with_block(
        pairs, list(chroms.chrom), str(block.get('block_chroms') or ''), replicates)
    members = pd.DataFrame(members, columns=['chrom', 'in_block'])
    cis_all, trans_all = chroms.cis.sum(), chroms.trans.sum() / 2
    summary = dict(n_chroms=len(scope), trans_total=int(pairs.trans_total.iloc[0]) if len(pairs) else 0,
                   trans_fraction=trans_all / (cis_all + trans_all) if cis_all + trans_all else np.nan,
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
    # the share the product expected sums to is in on_these_data (expected_basis), printed under the main reading
    if boot_facts.get('draws'):
        notes.append(f"Each pair O/E has a 95% interval and one-sided p from {boot_facts['draws']} genomic block "
                     f"bootstrap draws ({boot_facts['block_bp'] / 1e6:g} Mb blocks reweighted within chromosomes, the expected "
                     "model refitted in every draw); q_enriched and q_depleted are Benjamini-Hochberg q over the "
                     f"{len(rows)} pairs. p_enriched_half_block and p_enriched_double_block repeat it at half and twice the block size. "
                     "A per-read Poisson test overstates certainty: contacts of nearby loci are correlated (overdispersed "
                     f"counts), and the bootstrap SE of log2 O/E is a median {boot_facts['median_se_ratio']:.3g} times the "
                     "per-read Poisson SE (se_ratio).")
    if boot_facts.get('note'):
        notes.append(boot_facts['note'])
    if floats:
        notes.append(T.FLOAT_PIXELS)
    if block.get('not_evaluable'):
        notes.append(f'no chromosome block: {block["not_evaluable"]}')
    left_out = [c for c in names if c not in scope]
    facts = dict(read=f'{read_uri} ({clr.binsize} bp)', chroms=scope, chroms_left_out=left_out, expected=p['expected'],
                 on_these_data=[t for t in (basis, group) if t],
                 counts='raw counts summed over every pixel of that layer (no balancing; the sums do not depend on the '
                        'resolution)', block=dict(block_params, selected_by=T.SELECTED_BY), bootstrap=boot_facts, seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


def with_block(pairs, chroms, block_chroms, replicates=None):
    """Each chromosome's mean O/E with the chromosomes of the block (a member: with the other members), its 95% in-map
    interval from the pair bootstrap draws (the block kept fixed), and the sentence of the group reading on this data.
    The block is the tightest node of the tree. The chromosomes outside it that contact it above 1 are ranked and cut at
    the largest step down to 1: the ones above the step contact the block nearly as much as its members do. The step
    sets a group apart only where it holds in the draws: the 95% interval of the paired difference, in each draw,
    between the lowest chromosome above it and the highest one below it (or 1) lies above 0. Otherwise the ranking runs
    on within the in-map variation and the ranking, not a boundary, is the reading. Chromosomes whose own interval reaches
    1 are named. No field rule fixes a group."""
    def means(oe_of):
        out = []
        for c in chroms:
            partners = [oe_of.get((c, b), np.nan) for b in block if b != c]
            out.append(float(np.nanmean(partners)) if np.isfinite(partners).any() else np.nan)
        return out

    def lookup(values):
        oe = {}
        for a, b, v in zip(pairs.chrom1, pairs.chrom2, values):
            oe[(a, b)] = oe[(b, a)] = float(v)
        return oe

    nan = [np.nan] * len(chroms)
    block = [c for c in block_chroms.split(',') if c]
    if not block:
        return nan, nan, nan, ''
    values = means(lookup(pairs.oe))
    low, high, draws = nan, nan, None
    if replicates is not None and len(replicates):
        draws = np.array([means(lookup(r)) for r in replicates])
        with np.errstate(invalid='ignore'):
            low, high = list(np.nanquantile(draws, 0.025, axis=0)), list(np.nanquantile(draws, 0.975, axis=0))
    rank = sorted(((v, i) for i, (c, v) in enumerate(zip(chroms, values)) if c not in block and np.isfinite(v) and v > 1),
                  reverse=True)
    head = f'the block {", ".join(block)}'
    if not rank:
        return values, low, high, (f'{head} is the group on this map: no other chromosome\'s mean O/E with it is above 1 '
                                   '(the oe_with_block line)')
    steps = [v for v, _ in rank] + [1.0]
    cut = int(np.argmax([steps[i] - steps[i + 1] for i in range(len(rank))]))
    above = ', '.join(chroms[i] for _, i in rank[:cut + 1])
    ranking = ', '.join(f'{chroms[i]} {values[i]:.2f}' for _, i in rank)
    at_one = [chroms[i] for _, i in rank if np.isfinite(low[i]) and low[i] <= 1]
    ones = (f'; the interval of {", ".join(at_one)} reaches 1' if at_one else '')
    if draws is None:
        return values, low, high, (f'{head}; the largest step down to 1 in the other chromosomes\' mean O/E with it lies '
                                   f'after {chroms[rank[cut][1]]}, with no bootstrap draws to set it against: report the '
                                   f'block and the ranking above 1: {ranking} (the oe_with_block line){ones}')
    last = rank[cut][1]
    first = rank[cut + 1][1] if cut + 1 < len(rank) else None
    diff = draws[:, last] - (draws[:, first] if first is not None else 1.0)
    diff = diff[np.isfinite(diff)]
    lo, hi = (np.quantile(diff, 0.025), np.quantile(diff, 0.975)) if len(diff) else (np.nan, np.nan)
    gap = f'(the step {steps[cut] - steps[cut + 1]:.2f}, interval {lo:.2f} to {hi:.2f} in the same draws)'
    if lo > 0:
        return values, low, high, (f'{head} with {above} is the group read off this map: {above} {"lies" if cut == 0 else "lie"} above the largest '
                                   f'step down to 1 in the other chromosomes\' mean O/E with the block {gap}, and the '
                                   f'others are outside it (above 1: {ranking}; the oe_with_block line){ones}')
    return values, low, high, (f'{head} is the group on this map, with the other chromosomes ranked by their mean O/E '
                               f'with it (the oe_with_block line) and no boundary in that ranking: the largest step down '
                               f'to 1, after {chroms[rank[cut][1]]} {gap}, reaches 0. Report the block and the ranking '
                               f'above 1: {ranking}{ones}')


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


def bootstrap(read, scope, pairs, p):
    """Add the block-bootstrap columns to `pairs` (in place) and return the facts."""
    draws, block_bp = int(p['bootstrap_draws']), int(p['bootstrap_block_bp'])
    if draws <= 0 or not len(pairs):
        return {'draws': 0}, None
    clr, uri = read
    facts = {'draws': draws, 'block_bp': block_bp, 'read': f'{uri} ({clr.binsize} bp)', 'seed': int(p['seed']),
             'weights': 'Bayesian bootstrap (flat Dirichlet) over the blocks of each chromosome'}
    if clr.binsize and clr.binsize > block_bp // 2:
        facts['note'] = (f'The bootstrap read {clr.binsize} bp bins, more than half the {block_bp / 1e6:g} Mb block: '
                         'blocks hold few bins.')
    upper = np.triu_indices(len(scope), 1)
    for size, prefix in ((block_bp, ''), (block_bp // 2, 'half_block_'), (block_bp * 2, 'double_block_')):
        chrom_of_block, matrix = T.block_counts(clr, scope, size)
        if prefix == '':
            sums = T._chrom_sums(matrix, chrom_of_block, len(scope))[upper]
            if not np.allclose(sums, pairs.observed.to_numpy(float), rtol=1e-9, atol=0):
                raise ValueError('block sums do not reproduce the observed pair contacts')
            facts['blocks_per_chromosome'] = dict(zip(scope, np.bincount(chrom_of_block, minlength=len(scope)).tolist()))
        replicates = T.pair_bootstrap(matrix, chrom_of_block, len(scope), p['expected'], draws, int(p['seed']))
        columns, finite = T.bootstrap_columns(pairs.oe.to_numpy(float), replicates)
        if prefix == '':
            main_replicates = replicates
            for name in columns:
                pairs[name] = columns[name].to_numpy()
            # the other expected model's interval from the same draws (same seed: the same block weights)
            other = T.pair_bootstrap(matrix, chrom_of_block, len(scope), pairs.other_expected.iloc[0], draws,
                                     int(p['seed']))
            other_columns, _ = T.bootstrap_columns(pairs.oe_other_expected.to_numpy(float), other)
            pairs['oe_other_expected_low'] = other_columns['oe_low'].to_numpy()
            pairs['oe_other_expected_high'] = other_columns['oe_high'].to_numpy()
            pairs['q_enriched'] = np.asarray(bh(pairs.p_enriched.to_numpy(float))['q'], dtype=float)
            pairs['q_depleted'] = np.asarray(bh(pairs.p_depleted.to_numpy(float))['q'], dtype=float)
            facts['fdr'] = 'Benjamini-Hochberg 1995 over the pairs, separately for p_enriched and p_depleted'
            pairs['bootstrap_draws'] = finite
            facts['failed_draws'] = int(draws - finite.min()) if len(finite) else 0
        else:
            pairs[f'p_enriched_{prefix[:-1]}'] = columns['p_enriched'].to_numpy()
    with np.errstate(divide='ignore'):
        pairs['poisson_log2_se'] = 1 / (np.log(2) * np.sqrt(pairs.observed.to_numpy(float)))
    pairs['se_ratio'] = pairs.log2_oe_se / pairs.poisson_log2_se
    facts['median_se_ratio'] = float(pairs.se_ratio.median())
    return facts, main_replicates


if __name__ == '__main__':
    main()

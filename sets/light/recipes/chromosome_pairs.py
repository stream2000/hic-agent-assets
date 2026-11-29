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

In-map uncertainty of each pair O/E (added 11-27): a genomic block bootstrap (Kuensch 1989; Bickel et al. 2010 for
genome-wide statistics). Every chromosome is cut into blocks of bootstrap_block_bp; in each of bootstrap_draws replicates
the blocks get Bayesian bootstrap weights within their chromosome (Rubin 1981) and the observed contacts, margins and
expected are recomputed. pairs.tsv gains the 95% percentile interval, the SE of log2 O/E, one-sided p for O/E > 1 and
O/E < 1 (Efron & Tibshirani 1993), BH q for O/E > 1, p at half and at twice the block size, and the SE a per-read
Poisson count would give. Reads near each other on a chromosome are not independent, so the per-read SE is smaller.

Beside the O/E, each pair's trans_probability (contacts over length1 x length2, as cis_trans_probability) and each
chromosome's top partner by either (decision points, 2026-11-29): the two rank a chromosome's partners differently.

Outputs: pairs.tsv, chromosomes.tsv, blocks.tsv, block_members.tsv, summary.tsv."""
import numpy as np
import pandas as pd

import _trans as T
from _hic import Timer, read_job, select_chroms, write_result

PAIR_COLUMNS = ['chrom1', 'chrom2', 'observed', 'trans1', 'trans2', 'trans_total', 'expected', 'oe', 'log2_oe']
CHROM_COLUMNS = ['chrom', 'cis', 'trans', 'total', 'trans_fraction']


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
    floats = matrix.dtype.kind == 'f'
    chroms = []
    for i, chrom in enumerate(scope):
        cis, trans = T.as_number(matrix[i, i], floats), T.as_number(matrix[i].sum() - matrix[i, i], floats)
        chroms.append(dict(chrom=chrom, cis=cis, trans=trans, total=cis + trans,
                           trans_fraction=trans / (cis + trans) if cis + trans else np.nan))
    chroms = pd.DataFrame(chroms, columns=CHROM_COLUMNS)
    block_params = {'B': int(p['B']), 'seed': int(p['seed']), 'min_block_size': int(p['min_block_size']),
                    'max_block_share': float(p['max_block_share'])}
    boot_facts = bootstrap(clr_blocks(job['inputs']['map'], int(p['bootstrap_block_bp'])), scope, pairs, p)
    block, members = T.one_sample(pairs, block_params)
    # the other normalization of a pair (cis_trans_probability's trans_probability): contacts per possible bp^2, an
    # equal rate for every pair; it ranks a chromosome's partners by raw contact rate, not by preference beyond T_i T_j
    sizes = {c: int(clr.chromsizes[c]) for c in scope}
    pairs['possible_bp2'] = [sizes[a] * sizes[b] for a, b in zip(pairs.chrom1, pairs.chrom2)]
    pairs['trans_probability'] = pairs.observed.to_numpy(float) / pairs.possible_bp2.to_numpy(float)
    chroms['top_partner_oe'] = [_top(pairs, c, 'oe') for c in chroms.chrom]
    chroms['top_partner_probability'] = [_top(pairs, c, 'trans_probability') for c in chroms.chrom]
    blocks = pd.DataFrame([block]).reindex(columns=T.BLOCK_COLUMNS)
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
    if rows:
        notes.append(T.expected_sum_note('this map', (r['expected'] for r in rows), rows[0]['trans_total'], p['expected']))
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
                 counts='raw counts summed over every pixel of that layer (no balancing; the sums do not depend on the '
                        'resolution)', block=dict(block_params, selected_by=T.SELECTED_BY), bootstrap=boot_facts, seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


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
        return {'draws': 0}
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
            for name in columns:
                pairs[name] = columns[name].to_numpy()
            pairs['q_enriched'] = T.bh(pairs.p_enriched.to_numpy())
            pairs['q_depleted'] = T.bh(pairs.p_depleted.to_numpy())
            facts['fdr'] = 'Benjamini-Hochberg 1995 over the pairs, separately for p_enriched and p_depleted'
            pairs['bootstrap_draws'] = finite
            facts['failed_draws'] = int(draws - finite.min()) if len(finite) else 0
        else:
            pairs[f'p_enriched_{prefix[:-1]}'] = columns['p_enriched'].to_numpy()
    with np.errstate(divide='ignore'):
        pairs['poisson_log2_se'] = 1 / (np.log(2) * np.sqrt(pairs.observed.to_numpy(float)))
    pairs['se_ratio'] = pairs.log2_oe_se / pairs.poisson_log2_se
    facts['median_se_ratio'] = float(pairs.se_ratio.median())
    return facts


if __name__ == '__main__':
    main()

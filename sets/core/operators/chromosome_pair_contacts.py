"""Contacts between whole chromosomes: the chromosome x chromosome raw contact table of each sample, the observed /
expected trans contacts of every pair of chromosomes (Lieberman-Aiden et al. 2009, Fig. 2B), each chromosome's
trans fraction. Each condition's pair O/E against the control's is chromosome_pair_change, a table step over the
pairs table (so the per-sample numbers do not wait for a control).

Expected (Lieberman-Aiden et al. 2009, as restated by Wang et al. 2013 PLoS One 8:e58793, Methods: "the expected
number of contacts between chromosome i and j was calculated by" f_i f_j N, "where f_i and f_j are the fractions of
inter-chromosomal reads associated with i and j, respectively, and N is the total number of inter-chromosomal reads"):
over the chromosomes in scope, T_i = the trans contacts with one end on i, N = all trans contacts (each counted once),
f_i = T_i / 2N (each trans contact has two ends, so the f_i sum to 1) and E_ij = 2 N f_i f_j = T_i T_j / 2N for the
unordered pair. The expected of all pairs adds up to N (1 - sum f_i^2), close to N when no chromosome holds a large
share of the trans ends (0.95 N over the 22 autosomes of the lab RPE maps, median O/E 1.05), so the O/E sits near 1,
as the figure's two-fold scale does. Raw counts: the marginals T_i carry each chromosome's coverage and trans propensity, so the O/E is
the preference of a pair beyond them; no balancing is read.

The sums are taken over every pixel of one resolution, so they do not depend on the bin size: the coarsest resolution
the file stores is read (an mcool), else the matrix as given (a single cooler, e.g. one converted from a .hic)."""
import numpy as np
import pandas as pd
import cooler

from . import _chromnames
from ._common import output, write_table
from ._juicer import require_cooler

CHUNK = 20_000_000
FOLDER = 'result/chromosome_pairs'
PAIR_COLUMNS = ['sample', 'condition', 'chrom1', 'chrom2', 'observed', 'trans1', 'trans2', 'trans_total', 'expected',
                'oe', 'log2_oe']
CHROM_COLUMNS = ['sample', 'condition', 'chrom', 'cis', 'trans', 'total', 'trans_fraction']


def coarsest(obj):
    """The cooler to sum: the coarsest resolution of an mcool, else the matrix's own URI."""
    groups = [g for g in cooler.fileops.list_coolers(str(obj.path)) if g.startswith('/resolutions/')]
    if not groups:
        return cooler.Cooler(obj.uri)
    return cooler.Cooler(f"{obj.path}::{max(groups, key=lambda g: int(g.rsplit('/', 1)[1]))}")


def chromosome_counts(clr):
    """(chromosome names, symmetric int64 matrix of raw contacts between every two chromosomes; the diagonal is the
    cis contacts of each chromosome, the main diagonal of the map included)."""
    names = list(clr.chromnames)
    k = len(names)
    chrom_of = pd.Categorical(clr.bins()['chrom'][:], categories=names).codes.astype(np.int64)
    upper = np.zeros(k * k, dtype=np.int64)
    with clr.open('r') as h5:
        b1, b2, count = h5['pixels/bin1_id'], h5['pixels/bin2_id'], h5['pixels/count']
        for lo in range(0, int(clr.info['nnz']), CHUNK):
            a, b = chrom_of[b1[lo:lo + CHUNK]], chrom_of[b2[lo:lo + CHUNK]]
            upper += np.bincount(a * k + b, weights=count[lo:lo + CHUNK], minlength=k * k).astype(np.int64)
    m = upper.reshape(k, k)
    return names, m + m.T - np.diag(np.diag(m))


def scope_of(names, sizes, asked):
    if not asked:
        return list(names)
    renamed = _chromnames.rename(asked, names, sizes)
    scope = [renamed.get(c, c) for c in asked]
    missing = [c for c in scope if c not in names]
    if missing:
        raise ValueError(f"chroms {missing} are not in the matrix (it has {_chromnames.show(names, 30)})")
    if len(scope) < 2:
        raise ValueError(f'contacts between chromosomes need at least two chromosomes; chroms gives {scope}')
    return scope


def enrichment(matrix, scope):
    """[(chrom1, chrom2, observed, T1, T2, N, expected, oe)] of every unordered pair of the scope (Lieberman-Aiden 2009)."""
    off = matrix.astype(float)
    np.fill_diagonal(off, 0)
    trans = off.sum(axis=1)
    total = off.sum() / 2
    rows = []
    for a in range(len(scope)):
        for b in range(a + 1, len(scope)):
            expected = trans[a] * trans[b] / (2 * total) if total else np.nan
            observed = int(matrix[a, b])
            oe = observed / expected if expected else np.nan
            rows.append(dict(chrom1=scope[a], chrom2=scope[b], observed=observed, trans1=int(trans[a]),
                             trans2=int(trans[b]), trans_total=int(total), expected=float(expected), oe=float(oe),
                             log2_oe=float(np.log2(oe)) if oe and np.isfinite(oe) else np.nan))
    return rows


def run(ctx, inputs, params):
    asked = list(params.get('chroms') or [])
    pairs, chroms, read, read_sizes = [], [], {}, {}
    scope0 = None
    for obj in inputs['matrices']:
        require_cooler(obj, 'chromosome_pair_contacts')
        sample, condition = obj.facts['sample'], obj.facts.get('condition')
        clr = coarsest(obj)
        names, full = chromosome_counts(clr)
        scope = scope_of(names, dict(clr.chromsizes), asked)
        if scope0 is not None and [_chromnames.key(c) for c in scope] != [_chromnames.key(c) for c in scope0]:
            raise ValueError(f'{sample} has the chromosomes {_chromnames.show(scope, 30)}, an earlier sample '
                             f'{_chromnames.show(scope0, 30)}: chromosome pairs can only be compared over the same chromosomes')
        scope0 = scope0 or scope
        idx = [names.index(c) for c in scope]
        matrix = full[np.ix_(idx, idx)]
        if clr.binsize is not None:
            read_sizes.setdefault(sample, set()).add(int(clr.binsize))
        read[sample] = f'{clr.filename}::{clr.root} ({clr.binsize} bp)'
        for row in enrichment(matrix, scope0):
            pairs.append(dict(sample=sample, condition=condition, **row))
        for i, chrom in enumerate(scope0):
            cis, trans = int(matrix[i, i]), int(matrix[i].sum() - matrix[i, i])
            chroms.append(dict(sample=sample, condition=condition, chrom=chrom, cis=cis, trans=trans, total=cis + trans,
                               trans_fraction=trans / (cis + trans) if cis + trans else np.nan))
    (ctx.staging / FOLDER).mkdir(parents=True, exist_ok=True)
    pair_path = write_table(ctx, f'{FOLDER}/pairs.parquet', pd.DataFrame(pairs, columns=PAIR_COLUMNS), tsv=True)
    chrom_path = write_table(ctx, f'{FOLDER}/chromosomes.parquet', pd.DataFrame(chroms, columns=CHROM_COLUMNS), tsv=True)
    (ctx.staging / FOLDER / 'README.md').write_text(
        'pairs.tsv: for each sample and each pair of chromosomes in scope, the raw contacts between them (observed), '
        'the trans contacts of each with every other chromosome in scope (trans1, trans2), all trans contacts in scope '
        '(trans_total, N) and the expected contacts of Lieberman-Aiden et al. 2009: expected = trans1 x trans2 / (2 N) '
        '(the product of the two chromosomes\' shares of trans read ends times 2N), oe = observed / expected, log2_oe. '
        'O/E above 1: the two chromosomes contact each other more than their own trans contacts predict. '
        'chromosomes.tsv: per chromosome its cis contacts (both ends on it, the main diagonal included), trans contacts '
        'with the other chromosomes in scope, and trans_fraction = trans / (cis + trans). '
        'Raw counts summed over all pixels of one resolution (the sums do not depend on the bin size): '
        + '; '.join(f'{s}: {p}' for s, p in read.items()) + '\n')
    out = output('pairs', pair_path, facts={'chromosomes': scope0})
    out.files['chromosomes'] = chrom_path
    out.stats['read'] = read
    sizes = set().union(*read_sizes.values())
    if len(sizes) == 1:
        out.stats['read_bin_size'] = sizes.pop()
    elif sizes:
        out.stats['read_bin_size'] = {sample: next(iter(bins)) if len(bins) == 1 else sorted(bins)
                                      for sample, bins in read_sizes.items()}
    out.stats['chromosomes'] = len(scope0 or [])
    return out

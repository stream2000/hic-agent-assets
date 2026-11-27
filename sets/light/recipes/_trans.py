"""Trans-contact family helpers (cis_trans_probability, chromosome_pair_enrichment). Runs inside the registered compute
image. Carried over from the core set at tag compile-final-20261126 with the engine dependencies removed, logic unchanged:
- chromosome_pair_contacts: chromosome_counts, expected_pairs, _fit_trans_margins, enrichment, coarsest
- chromosome_pair_blocks: matrix_of, tree_nodes, ratio, best_node, p_value, one_sample (the block of chromosomes)
- cis_trans_probability: cis_counts; cis_trans_plateau: local_slopes, plateau, crossing.
Added 11-27: block_counts, pair_bootstrap (an in-map interval and one-sided p for each pair O/E, genomic block bootstrap).
Plain functions; no engine import."""
import cooler
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

CHUNK = 20_000_000
PRODUCT = 'product'
QUASI_INDEPENDENCE = 'quasi_independence'
PRODUCT_NOTE = 'the product model also gives mass to same-chromosome pairs'
QUASI_NOTE = 'the quasi-independence fit matches each chromosome’s trans total'
MIN_WINDOW_BANDS = 4  # a slope needs this many bands with a positive probability in its window
SELECTED_BY = ('the node of the average-linkage tree of -log2 O/E with the largest ratio of its mean O/E inside to its mean '
               'O/E of the pairs with one chromosome inside, among nodes of min_block_size to max_block_share of the chromosomes')
BLOCK_COLUMNS = ['n_chroms', 'n_block', 'block_chroms', 'mean_oe_within', 'mean_oe_between', 'oe_ratio',
                 'null_mean_label', 'p_label', 'null_mean_selected', 'p_selected', 'p_floor', 'B', 'seed', 'min_block_size',
                 'max_block_share', 'selected_by', 'n', 'min_n', 'not_evaluable']


FLOAT_PIXELS = ('the count column holds non-integer values (author-corrected or normalised signal, not ligation counts): '
                'the contacts are float sums of the stored values')


def float_pixels(clr):
    """True when the count column is stored as floats: its sums are sums of the stored values, kept as floats (never
    truncated), and they are not raw ligation counts (core set _common.float_pixels, after the tag: A02)."""
    with clr.open('r') as h5:
        return not np.issubdtype(h5['pixels/count'].dtype, np.integer)


def as_number(value, floats):
    return float(value) if floats else int(value)


def short_of(n, minimum, unit, needed_for):
    n = int(n)
    if n >= minimum:
        return None
    given = f'{n} given' if n else 'none given'
    return dict(n=n, min_n=int(minimum), not_evaluable=f'{minimum} {unit} needed for {needed_for}, {given}')


def coarsest(uri):
    """(cooler to sum, its URI): the coarsest resolution of the same .mcool file, else the map as given. Sums over every
    pixel do not depend on the resolution (each layer aggregates the same contacts)."""
    path = uri.split('::', 1)[0]
    try:
        groups = [g for g in cooler.fileops.list_coolers(path) if g.startswith('/resolutions/')]
    except Exception:
        groups = []
    if not groups:
        return cooler.Cooler(uri), uri
    chosen = f"{path}::{max(groups, key=lambda g: int(g.rsplit('/', 1)[1]))}"
    return cooler.Cooler(chosen), chosen


def chromosome_counts(clr):
    """(chromosome names, symmetric int64 matrix of raw contacts between every two chromosomes; the diagonal is the
    cis contacts of each chromosome, the main diagonal of the map included)."""
    names = list(clr.chromnames)
    k = len(names)
    chrom_of = pd.Categorical(clr.bins()['chrom'][:], categories=names).codes.astype(np.int64)
    kind = np.float64 if float_pixels(clr) else np.int64       # float signal is summed as floats, never truncated
    upper = np.zeros(k * k, dtype=kind)
    with clr.open('r') as h5:
        b1, b2, count = h5['pixels/bin1_id'], h5['pixels/bin2_id'], h5['pixels/count']
        for lo in range(0, int(clr.info['nnz']), CHUNK):
            a, b = chrom_of[b1[lo:lo + CHUNK]], chrom_of[b2[lo:lo + CHUNK]]
            upper += np.bincount(a * k + b, weights=count[lo:lo + CHUNK], minlength=k * k).astype(kind)
    m = upper.reshape(k, k)
    return names, m + m.T - np.diag(np.diag(m))


def block_counts(clr, scope, block_bp):
    """(chromosome index of every block, symmetric matrix of raw trans contacts between blocks): each chromosome of
    `scope` cut into consecutive blocks of block_bp from its start (the last one shorter); a bin belongs to the block of
    its start. Cis pixels are left out; the block sums of a chromosome pair add up to its observed contacts."""
    names = list(clr.chromnames)
    sizes = clr.chromsizes
    first, chrom_of_block = {}, []
    for k, chrom in enumerate(scope):
        first[chrom] = len(chrom_of_block)
        chrom_of_block += [k] * max(1, int(np.ceil(int(sizes[chrom]) / block_bp)))
    n = len(chrom_of_block)
    bins = clr.bins()[['chrom', 'start']][:]
    chrom = bins.chrom.astype(str).to_numpy()
    block = np.full(len(bins), -1, dtype=np.int64)
    scope_of = np.full(len(bins), -1, dtype=np.int64)
    for k, name in enumerate(scope):
        rows = chrom == name
        block[rows] = first[name] + bins.start.to_numpy()[rows] // int(block_bp)
        scope_of[rows] = k
    kind = np.float64 if float_pixels(clr) else np.int64
    upper = np.zeros(n * n, dtype=np.float64)
    with clr.open('r') as h5:
        b1, b2, count = h5['pixels/bin1_id'], h5['pixels/bin2_id'], h5['pixels/count']
        for lo in range(0, int(clr.info['nnz']), CHUNK):
            i, j = b1[lo:lo + CHUNK], b2[lo:lo + CHUNK]
            keep = (scope_of[i] >= 0) & (scope_of[j] >= 0) & (scope_of[i] != scope_of[j])
            upper += np.bincount(block[i[keep]] * n + block[j[keep]], weights=count[lo:lo + CHUNK][keep], minlength=n * n)
    m = upper.reshape(n, n).astype(kind)
    return np.asarray(chrom_of_block), m + m.T


def _chrom_sums(block_matrix, chrom_of_block, n_chroms, weights=None):
    """Chromosome-by-chromosome sums of a block matrix, each block's rows and columns scaled by its weight."""
    m = block_matrix.astype(float)
    if weights is not None:
        m = m * weights[:, None] * weights[None, :]
    member = np.zeros((n_chroms, len(chrom_of_block)))
    member[chrom_of_block, np.arange(len(chrom_of_block))] = 1.0
    return member @ m @ member.T


def pair_bootstrap(block_matrix, chrom_of_block, n_chroms, model, draws, seed):
    """O/E of every pair (a, b > a, in enrichment's order) in `draws` genomic block bootstrap replicates: in each, the
    blocks of every chromosome get Bayesian bootstrap weights (n_c times a flat Dirichlet over its n_c blocks; Rubin 1981)
    and observed contacts, trans margins and the expected model are recomputed from the reweighted block matrix.
    Weights are positive, so no replicate loses a chromosome. Returns an array (draws, pairs)."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(chrom_of_block, minlength=n_chroms)
    upper = np.triu_indices(n_chroms, 1)
    out = np.full((int(draws), len(upper[0])), np.nan)
    for d in range(int(draws)):
        weights = rng.gamma(1.0, 1.0, len(chrom_of_block))
        for c in range(n_chroms):
            inside = chrom_of_block == c
            weights[inside] *= counts[c] / weights[inside].sum()
        matrix = _chrom_sums(block_matrix, chrom_of_block, n_chroms, weights)
        np.fill_diagonal(matrix, 0)
        trans, total = matrix.sum(axis=1), matrix.sum() / 2
        try:
            fitted = expected_pairs(trans, total, model)
        except RuntimeError:
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            out[d] = matrix[upper] / fitted[upper]
    return out


def bootstrap_columns(observed_oe, replicates, prefix=''):
    """Per pair: 95% percentile interval of O/E, bootstrap SE of log2 O/E, and one-sided bootstrap p for O/E > 1 and
    O/E < 1, (1 + replicates on the other side of 1) / (1 + finite replicates) (Efron & Tibshirani 1993 ch. 13, 16)."""
    finite = np.isfinite(replicates) & (replicates > 0)
    n = finite.sum(axis=0)
    rows = []
    for k in range(replicates.shape[1]):
        values = replicates[finite[:, k], k]
        if not len(values):
            rows.append({f'{prefix}{c}': np.nan for c in ('oe_low', 'oe_high', 'log2_oe_se', 'p_enriched', 'p_depleted')})
            continue
        rows.append({f'{prefix}oe_low': float(np.quantile(values, 0.025)), f'{prefix}oe_high': float(np.quantile(values, 0.975)),
                     f'{prefix}log2_oe_se': float(np.std(np.log2(values), ddof=1)) if len(values) > 1 else np.nan,
                     f'{prefix}p_enriched': (1 + int((values <= 1).sum())) / (1 + len(values)),
                     f'{prefix}p_depleted': (1 + int((values >= 1).sum())) / (1 + len(values))})
    return pd.DataFrame(rows), n


def bh(p):
    """Benjamini-Hochberg q values (1995) over the finite p."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok):
        order = ok[np.argsort(p[ok])]
        ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
        q[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return q


def expected_pairs(trans, total, model):
    """Symmetric matrix of expected counts. The diagonal is excluded from the pair table."""
    if model not in (PRODUCT, QUASI_INDEPENDENCE):
        raise ValueError(f'Unknown chromosome-pair expected model {model!r}')
    if not total:
        return np.full((len(trans), len(trans)), np.nan)
    if model == PRODUCT:
        return np.outer(trans, trans) / (2 * total)
    return _fit_trans_margins(trans, total)


def _fit_trans_margins(trans, total):
    """Symmetric IPF for E_ij = a_i a_j, with the diagonal fixed at zero."""
    hub = int(np.argmax(trans))
    others = np.arange(len(trans)) != hub
    if trans[hub] == total:
        # On this boundary all contacts must touch the largest chromosome.
        expected = np.zeros((len(trans), len(trans)))
        expected[hub, others] = expected[others, hub] = trans[others]
        return expected

    margins = trans / total
    fitted = np.outer(margins, margins)
    np.fill_diagonal(fitted, 0)
    active = np.flatnonzero(trans)
    peripheral = np.ix_(others, others)
    peripheral_mass = 2 * (total - trans[hub]) / total
    for _ in range(10_000):
        # This redundant margin keeps IPF fast near the boundary where almost all contacts touch the hub.
        fitted[peripheral] *= peripheral_mass / fitted[peripheral].sum()
        for i in active:
            scale = margins[i] / fitted[i].sum()
            fitted[i, :] *= scale
            fitted[:, i] *= scale
        if np.allclose(fitted.sum(axis=1), margins, rtol=1e-10, atol=0):
            return fitted * total
    raise RuntimeError('Chromosome-pair quasi-independence did not converge to the trans margins')


def expected_sum_note(label, expected, total, model):
    if not total:
        return f'{label} has no observed trans contacts in scope.'
    detail = PRODUCT_NOTE if model == PRODUCT else QUASI_NOTE
    return f'For {label}, expected sums to {100 * sum(expected) / total:.1f}% of the observed trans contacts ({detail}).'


def enrichment(matrix, scope, model=PRODUCT):
    """[(chrom1, chrom2, observed, T1, T2, N, expected, oe)] of every unordered pair of the scope (Lieberman-Aiden 2009)."""
    off = matrix.astype(float)
    np.fill_diagonal(off, 0)
    trans = off.sum(axis=1)
    total = off.sum() / 2
    fitted = expected_pairs(trans, total, model)
    rows = []
    floats = matrix.dtype.kind == 'f'
    for a in range(len(scope)):
        for b in range(a + 1, len(scope)):
            expected = fitted[a, b]
            observed = as_number(matrix[a, b], floats)
            oe = observed / expected if expected else np.nan
            rows.append(dict(chrom1=scope[a], chrom2=scope[b], observed=observed, trans1=as_number(trans[a], floats),
                             trans2=as_number(trans[b], floats), trans_total=as_number(total, floats), expected=float(expected), oe=float(oe),
                             log2_oe=float(np.log2(oe)) if oe and np.isfinite(oe) else np.nan))
    return rows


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


def cis_counts(clr, chrom, n_bins, width):
    """Sum each stored upper-triangle pixel once by the bin-start separation."""
    start, end = clr.extent(chrom)
    kind = np.float64 if float_pixels(clr) else np.int64
    counts = np.zeros(n_bins, dtype=kind)
    with clr.open('r') as h5:
        first, last = map(int, h5['indexes/bin1_offset'][[start, end]])
        pixels = h5['pixels']
        for offset in range(first, last, CHUNK):
            chunk = slice(offset, min(offset + CHUNK, last))
            delta = pixels['bin2_id'][chunk] - pixels['bin1_id'][chunk]
            keep = (delta > 0) & (pixels['bin2_id'][chunk] < end)
            distances = delta[keep] * clr.binsize // width
            np.add.at(counts, distances, pixels['count'][chunk][keep].astype(kind))
    return counts


def local_slopes(mid, prob, factor):
    """Slope of log10 probability on log10 distance at every band: least squares over the bands whose distance is within `factor`
    of its own and whose probability is above 0 (a zero has no logarithm). NaN where the window holds too few bands."""
    mid = np.asarray(mid, float)
    prob = np.asarray(prob, float)
    x, ok = np.log10(mid), prob > 0
    y = np.where(ok, np.log10(np.where(ok, prob, 1.0)), np.nan)
    half = np.log10(factor)
    slopes = np.full(len(mid), np.nan)
    for i in range(len(mid)):
        use = ok & (np.abs(x - x[i]) <= half + 1e-12)
        if use.sum() >= MIN_WINDOW_BANDS:
            xs, ys = x[use], y[use]
            xs = xs - xs.mean()
            slopes[i] = float((xs * (ys - ys.mean())).sum() / (xs ** 2).sum())
    return slopes


def plateau(part, factor, decay, span, minimum):
    """One row: the first band from which the smoothed log-log slope is never again below -decay, up to the longest band with
    `minimum` contacts."""
    part = part.sort_values('distance_mid_bp').reset_index(drop=True)
    row = dict(plateau_reached=False, plateau_distance_bp=np.nan, plateau_slope=np.nan, max_slope_after=np.nan,
               level_span_factor=np.nan, cis_contacts_at_plateau=np.nan, last_distance_bp=np.nan, last_slope=np.nan,
               slope_window_factor=factor, max_decay_slope=decay, min_level_span=span, min_band_contacts=minimum,
               n_bands=len(part), n=len(part), not_evaluable='')
    measurable = np.flatnonzero(part['cis_contacts'].to_numpy() >= minimum)
    if not len(measurable):
        row['not_evaluable'] = f'no distance band holds {minimum} contacts'
        return row
    part = part.iloc[:measurable[-1] + 1]
    mid, prob = part['distance_mid_bp'].to_numpy(float), part['cis_probability'].to_numpy(float)
    slopes = local_slopes(mid, prob, factor)
    row.update(last_distance_bp=float(mid[-1]), last_slope=float(slopes[-1]))
    level = np.isfinite(slopes) & (slopes >= -decay)
    first = len(level)
    while first > 0 and level[first - 1]:
        first -= 1
    if first == len(level):
        last = row['last_slope']
        row['not_evaluable'] = (f"the cis curve is still falling at the longest measurable band ({mid[-1] / 1e6:g} Mb): "
                                + (f"its log-log slope is {last:.2f}, below -{decay:g}" if np.isfinite(last) else
                                   f"its slope is not defined (fewer than {MIN_WINDOW_BANDS} bands with contacts in its window)")
                                + f"; no plateau within the chromosome ({len(part)} bands up to it)")
        return row
    achieved = mid[-1] / mid[first]
    row['level_span_factor'] = float(achieved)
    if achieved < span:
        row['not_evaluable'] = (f"the slope is no steeper than -{decay:g} only from {mid[first] / 1e6:g} Mb to the longest measurable "
                                f"band ({mid[-1] / 1e6:g} Mb), a span of {achieved:.2f}x, less than the {span:g}x a plateau needs")
        return row
    row.update(plateau_reached=True, plateau_distance_bp=float(mid[first]), plateau_slope=float(np.median(slopes[first:])),
               max_slope_after=float(np.max(slopes[first:])), cis_contacts_at_plateau=int(part['cis_contacts'].iloc[first]))
    return row


def crossing(part, minimum):
    """Read the crossing and the longest-distance ratio from bands with at least `minimum` contacts."""
    part = part.sort_values('distance_mid_bp').reset_index(drop=True)
    aggregate = float(part['trans_aggregate'].iloc[0])
    row = dict(trans_aggregate=aggregate, cis_reaches_trans=False, cis_reaches_trans_distance_bp=np.nan,
               cis_contacts_at_crossing=np.nan, last_distance_bp=np.nan, last_cis_contacts=np.nan, last_cis_over_trans=np.nan,
               bands_at_or_below_trans=0, n_bands=len(part), min_band_contacts=minimum, n=len(part), reason='', ratio_reason='')
    measurable = part.loc[part['cis_contacts'] >= minimum]
    if measurable.empty or not aggregate > 0:
        reason = (f"no distance band holds {minimum} contacts" if measurable.empty else
                  'the pooled trans probability is unavailable or nonpositive')
        row.update(reason=reason, ratio_reason=reason)
        return row
    last = measurable.iloc[-1]
    below = measurable.loc[measurable['cis_probability'] <= aggregate]
    row.update(last_distance_bp=float(last['distance_mid_bp']), last_cis_contacts=int(last['cis_contacts']),
               last_cis_over_trans=float(last['cis_probability']) / aggregate, bands_at_or_below_trans=len(below))
    if len(below):
        first = below.iloc[0]
        row.update(cis_reaches_trans=True, cis_reaches_trans_distance_bp=float(first['distance_mid_bp']),
                   cis_contacts_at_crossing=int(first['cis_contacts']))
    else:
        row['reason'] = (f"the cis probability stays above the trans probability over all {len(measurable)} measurable "
                         f"distance bands (up to {last['distance_mid_bp'] / 1e6:g} Mb) and never reaches the trans level")
    return row

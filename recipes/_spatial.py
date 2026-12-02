"""Permutation test preserving genomic position (regioneR-style circular shift) and block-bootstrap interval (ENCODE
Genome Structure Correction kind) for an association measured over objects on a genome (genes, bins, domains, sites).
The field's usual test (Mann-Whitney, Spearman over objects) stays the first reading; these stand beside it.

Objects on one chromosome are not independent: neighbours share a compartment, a domain, a mark and much of their
expression, so a p that counts objects as exchangeable is optimistic. Two standard corrections, both seeded:

- circular shift (regioneR circularRandomizeRegions in permTest, Gel et al. 2016; the family of GAT, Heger et al. 2013,
  and bedtools shuffle -chrom): in each draw one side of the association (a class track, the second quantity) is rotated along each
  chromosome by one uniform random offset, wrapping at the chromosome's end; the objects keep their positions, their
  order and their spacing, and each track keeps its own spatial structure; only the alignment of the two sides is
  broken. The statistic is recomputed on every draw. p_above / p_below = (1 + draws at or beyond the observed) /
  (1 + draws) (Phipson & Smyth 2010); p_perm = min(1, 2 min(p_above, p_below)), floor 2 / (draws + 1).
  The rotation moves rows: a bins table (rows of one width) is moved exactly as the bp shift moves it; a table of
  objects of uneven spacing (genes, domains) moves whole objects, so the order is kept and the spacing approximately.
  Offsets are drawn as interval_class_overlap draws them: per chromosome in sorted order,
  default_rng(seed).integers(0, rows of the chromosome, size=draws).
- block bootstrap over chromosome arms (the ENCODE Genome Structure Correction kind, Bickel et al. 2010, with arms in
  place of its fixed-length segments; Kuensch 1989; the cluster bootstrap of
  Davison & Hinkley 1997 §3.8): in each draw as many arms as there are are drawn with replacement, every object of a
  drawn arm enters with the arm's multiplicity, and the effect is recomputed; percentile 95 % interval. The arm is the
  block because contacts, compartments and domains do not run across the centromere, so no block length has to be
  chosen; where the assembly has no arms table each chromosome is one block. default_rng([seed, 1]).

Effects are computed on values sorted once: the rank-sum U (and auc = U / (n_a n_b)) and the medians of the two
classes, with weights for the bootstrap multiplicities, so a draw costs O(objects) and 1,000 draws of each kind over
50,000 objects take seconds. With weights 1 the numbers equal scipy.stats.mannwhitneyu's U and numpy's median.

Plain numpy and pandas; no engine import."""
import numpy as np
import pandas as pd

from _hic import name_map

DRAWS = 1000
TAIL = 0.025


# --------------------------------------------------------------------------------------------------- the floors

def shift_floor(draws):
    """Two-sided floor of p_perm."""
    return min(1.0, 2.0 / (int(draws) + 1))


def _tails(observed, null, name):
    """p_perm and the shift null of statistic `name` (z or rho): its mean, sd and 2.5-97.5 % range."""
    null = null[np.isfinite(null)]
    keys = (f'perm_{name}_mean', f'perm_{name}_sd', f'perm_{name}_low', f'perm_{name}_high')
    if not np.isfinite(observed) or not null.size:
        return dict(p_perm=np.nan, p_perm_above=np.nan, p_perm_below=np.nan, **dict.fromkeys(keys, np.nan),
                    perm_draws=int(null.size))
    tol = 1e-12 * max(1.0, abs(observed))
    above = (1 + int((null >= observed - tol).sum())) / (1 + null.size)
    below = (1 + int((null <= observed + tol).sum())) / (1 + null.size)
    stats = (float(null.mean()), float(null.std(ddof=1)) if null.size > 1 else np.nan,
             float(np.quantile(null, TAIL)), float(np.quantile(null, 1 - TAIL)))
    return dict(p_perm=min(1.0, 2 * min(above, below)), p_perm_above=above, p_perm_below=below,
                **dict(zip(keys, stats)), perm_draws=int(null.size))


# -------------------------------------------------------------------------------------------------- the rotation

class Rotation:
    """Rows of a table in genome order (chrom, position). draws() yields, per draw, an index array `src` such that row
    i reads row src[i] of the rotated side: src = chromosome start + (local index - offset) mod rows of the chromosome."""

    def __init__(self, chrom, position):
        chrom = np.asarray(chrom).astype(str)
        position = np.asarray(position, dtype=np.int64)
        order = np.lexsort((position, chrom))
        if not (order == np.arange(len(order))).all():
            raise ValueError('Rotation needs rows sorted by chromosome and position')
        self.names = sorted(set(chrom.tolist()))
        code = np.searchsorted(np.array(self.names), chrom)
        self.code = code
        self.size = np.bincount(code, minlength=len(self.names))
        self.first = np.r_[0, np.cumsum(self.size)[:-1]]
        self.local = np.arange(len(code)) - self.first[code]

    def offsets(self, draws, seed):
        rng = np.random.default_rng(int(seed))
        return np.stack([rng.integers(0, n, size=int(draws)) for n in self.size], axis=1)   # (draws, chromosomes)

    def draws(self, draws, seed):
        off = self.offsets(draws, seed)
        n = self.size[self.code]
        for b in range(int(draws)):
            yield self.first[self.code] + (self.local - off[b, self.code]) % n


def dense_grid(chrom, start, end):
    """(grid, row_of): the full bin grid of each chromosome from 0 to its last bin end (chrom, start, end, in genome
    order), and each given row's index in it, for a bins table of one width whose starts lie on the grid. A table
    that leaves out bins (unclassified bins of a class table) is then rotated as the genome is, gaps included, which
    is the bp shift of regioneR. Returns None for rows of uneven width (segments), which are rotated as rows."""
    chrom = np.asarray(chrom).astype(str)
    start, end = np.asarray(start, np.int64), np.asarray(end, np.int64)
    if not len(start):
        return None
    width = np.bincount(end - start).argmax() if (end - start).max() < 10 ** 8 else 0
    last_short = np.zeros(len(start), bool)
    frame = pd.DataFrame({'chrom': chrom, 'start': start, 'end': end})
    tail = frame.groupby('chrom').start.transform('max').to_numpy() == start
    last_short[tail] = (end - start)[tail] <= width            # a chromosome's last bin may be short
    if width <= 0 or not (((end - start) == width) | last_short).all() or (start % width).any():
        return None
    parts = []
    for c in sorted(set(chrom.tolist())):
        top = int(end[chrom == c].max())
        s0 = np.arange(0, top, width, dtype=np.int64)
        parts.append(pd.DataFrame({'chrom': c, 'start': s0, 'end': np.minimum(s0 + width, top)}))
    grid = pd.concat(parts, ignore_index=True)
    index = pd.Series(np.arange(len(grid)), index=pd.MultiIndex.from_arrays([grid.chrom, grid.start]))
    row_of = index.reindex(pd.MultiIndex.from_arrays([chrom, start])).to_numpy()
    return grid, row_of.astype(np.int64)


def bp_offsets(lengths, draws, seed):
    """(draws, chromosomes) offsets in bp, uniform in [0, length) per chromosome (lengths in the caller's chromosome
    order), drawn as Rotation.offsets draws rows: default_rng(seed).integers(0, length, size=draws) per chromosome."""
    rng = np.random.default_rng(int(seed))
    return np.stack([rng.integers(0, int(n), size=int(draws)) for n in lengths], axis=1)


# ------------------------------------------------------------------------------------------------------ the blocks

def arm_blocks(chrom, position, arms_path=None, notes=None):
    """(block id per object, block names, kind): the chromosome arm holding each object's position, from the assembly's
    arms table (chrom, start, end, name); a chromosome with no arm in the table is one block. kind: 'arms',
    'arms and whole chromosomes', or 'chromosomes'."""
    chrom = pd.Series(np.asarray(chrom).astype(str))
    position = np.asarray(position, dtype=np.int64)
    arms = None
    if arms_path:
        try:
            arms = pd.read_csv(arms_path, sep='\t')
            mapping = name_map(arms.chrom.astype(str).unique(), chrom.unique())
            arms['chrom'] = arms.chrom.astype(str).map(mapping)
            arms = arms.dropna(subset=['chrom'])
        except (OSError, ValueError, KeyError):
            arms = None
    label = chrom.to_numpy(object).copy()
    with_arms = set()
    if arms is not None and len(arms):
        for c, g in arms.groupby('chrom'):
            on = (chrom == c).to_numpy()
            if not on.any():
                continue
            g = g.sort_values('start')
            i = np.searchsorted(g.start.to_numpy(np.int64), position[on], side='right') - 1
            i = np.clip(i, 0, len(g) - 1)
            names = np.array([f'{c}:{n}' for n in g.name.astype(str)], dtype=object)
            label[on] = names[i]
            with_arms.add(c)
    whole = sorted(set(chrom) - with_arms)
    kind = 'arms' if not whole else ('chromosomes' if not with_arms else 'arms and whole chromosomes')
    if notes is not None and with_arms and whole:
        notes.append('bootstrap blocks: whole chromosomes for ' + ', '.join(whole[:12]) + (' ...' if len(whole) > 12 else '')
                     + ' (no arm in the arms table)')
    names, block = np.unique(label.astype(str), return_inverse=True)
    return block, names, kind


def block_weights(block, draws, seed):
    """Per draw the multiplicity of every object: the count of its block among as many blocks drawn with replacement
    as there are blocks holding objects."""
    present = np.unique(block)
    rng = np.random.default_rng([int(seed), 1])
    remap = np.full(int(block.max()) + 1 if len(block) else 0, -1)
    remap[present] = np.arange(len(present))
    local = remap[block]
    for _ in range(int(draws)):
        counts = np.bincount(rng.integers(0, len(present), size=len(present)), minlength=len(present))
        yield counts[local].astype(float)


def interval(values, tail=TAIL):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, np.nan
    return float(np.quantile(v, tail)), float(np.quantile(v, 1 - tail))


# ------------------------------------------------------------------------------- two classes compared on a value

class Sorted:
    """Finite values sorted once, with tie groups, for O(n) weighted rank-sums and medians."""

    def __init__(self, values):
        values = np.asarray(values, float)
        self.order = np.argsort(values, kind='stable')
        self.v = values[self.order]
        self.group = np.r_[0, np.cumsum(self.v[1:] != self.v[:-1])] if len(self.v) else np.zeros(0, int)
        self.n_groups = int(self.group[-1]) + 1 if len(self.v) else 0

    def sort(self, x):
        return np.asarray(x)[self.order]

    def u(self, a, b, w=None):
        """U = sum over a of (weight of b below + half the weight of b tied), weights w (all in sorted order);
        returns (U, weight of a, weight of b)."""
        w = np.ones(len(self.v)) if w is None else w
        wa, wb = np.where(a, w, 0.0), np.where(b, w, 0.0)
        per = np.bincount(self.group, weights=wb, minlength=self.n_groups)
        below = np.cumsum(per) - per
        U = float((wa * (below[self.group] + 0.5 * per[self.group])).sum())
        return U, float(wa.sum()), float(wb.sum())

    def median(self, mask, w=None):
        w = np.ones(len(self.v)) if w is None else w
        c = np.cumsum(np.where(mask, w, 0.0))
        total = c[-1] if len(c) else 0.0
        if total <= 0:
            return np.nan
        k = (total - 1) / 2
        lo = self.v[np.searchsorted(c, np.floor(k), side='right')]
        hi = self.v[np.searchsorted(c, np.ceil(k), side='right')]
        return float((lo + hi) / 2)


def u_z(s, a, b):
    """Mann-Whitney z of a against b (unweighted, in sorted order): (U - n_a n_b / 2) / sd, with the tie-corrected
    variance n_a n_b / 12 ((N + 1) - sum(t^3 - t) / (N (N - 1))) over the tie groups of the two classes (the
    normal-approximation statistic of the test; scipy mannwhitneyu method='asymptotic' without continuity
    correction). It standardises U for the class sizes, which a rotation changes, so draws compare."""
    U, na, nb = s.u(a, b)
    N = na + nb
    if na <= 0 or nb <= 0 or N < 2:
        return np.nan
    t = np.bincount(s.group, weights=(a | b).astype(float), minlength=s.n_groups)
    var = na * nb / 12.0 * ((N + 1) - float((t ** 3 - t).sum()) / (N * (N - 1)))
    return (U - na * nb / 2.0) / np.sqrt(var) if var > 0 else np.nan


def class_effects(s, a, b, w=None):
    """(median a - median b, auc) of two classes (boolean masks in sorted order), weighted."""
    U, na, nb = s.u(a, b, w)
    auc = U / (na * nb) if na > 0 and nb > 0 else np.nan
    return s.median(a, w) - s.median(b, w), auc


def class_reading(values, track_row, track_class, rotation, block, a, b, *, draws=DRAWS, seed=0, shift=True,
                  bootstrap=True):
    """Spatial reading of `a` against `b` (class labels) over objects with a finite value.
    values: per object; track_row: per object the row of the class track it reads (-1 = none); track_class: per track
    row its label (object array; None = unclassified); rotation: a Rotation over the track rows; block: per object its
    bootstrap block id. b == '__rest__' = every other labelled object.
    Shift statistic: the Mann-Whitney z of a against b (u_z), so a draw that puts more or fewer objects in a class
    compares with the observed one. Returns z, md_block_low/high, auc_block_low/high, n_blocks, p_perm and the shift
    null of z (perm_z_sd: how much wider than the exchangeable N(0, 1) neighbour dependence makes it)."""
    values = np.asarray(values, float)
    ok = np.isfinite(values) & (np.asarray(track_row) >= 0)
    rows = np.asarray(track_row)[ok]
    s = Sorted(values[ok])
    rows_s = s.sort(rows)
    labels = pd.Series(np.asarray(track_class, dtype=object))
    code = np.where(labels.eq(a), 1, np.where(labels.notna() & ~labels.eq(a), 3, 0)).astype(np.int8)
    if b != '__rest__':
        code[labels.eq(b).to_numpy()] = 2
        code[code == 3] = 0
    else:
        code[code == 3] = 2

    def masks(c):
        return c == 1, c == 2

    in_a, in_b = masks(code[rows_s])
    md, auc = class_effects(s, in_a, in_b)
    z = u_z(s, in_a, in_b)
    out = dict(z=z, n_blocks=0, md_block_low=np.nan, md_block_high=np.nan, auc_block_low=np.nan, auc_block_high=np.nan)
    if shift and np.isfinite(z):
        null = np.empty(int(draws))
        for k, src in enumerate(rotation.draws(draws, seed)):
            null[k] = u_z(s, *masks(code[src[rows_s]]))
        out.update(_tails(z, null, 'z'))
    else:
        out.update(_tails(np.nan, np.zeros(0), 'z'))
    if bootstrap and np.isfinite(auc):
        blk = s.sort(np.asarray(block)[ok])
        held = np.unique(blk[in_a | in_b])
        out['n_blocks'] = int(len(held))
        if len(held) >= 2:
            keep = np.isin(blk, held)
            mds, aucs = [], []
            for w in block_weights(np.where(keep, blk, held[0]), draws, seed):
                w = np.where(keep, w, 0.0)
                m, u = class_effects(s, in_a, in_b, w)
                mds.append(m)
                aucs.append(u)
            out['md_block_low'], out['md_block_high'] = interval(mds)
            out['auc_block_low'], out['auc_block_high'] = interval(aucs)
    return out


# ------------------------------------------------------------------------------- two quantities over the objects

def _wranks(s, w):
    """Mid-ranks of the expanded multiset, per sorted position: weight below the tie group + (group weight + 1) / 2."""
    per = np.bincount(s.group, weights=w, minlength=s.n_groups)
    below = np.cumsum(per) - per
    return below[s.group] + (per[s.group] + 1) / 2


def _wpearson(x, y, w):
    W = w.sum()
    if W <= 0:
        return np.nan
    mx, my = (w * x).sum() / W, (w * y).sum() / W
    dx, dy = x - mx, y - my
    den = np.sqrt((w * dx * dx).sum() * (w * dy * dy).sum())
    return float((w * dx * dy).sum() / den) if den > 0 else np.nan


def _wresidual(a, w, groups=None, covariate=None):
    """a minus its weighted category means (groups), or minus a weighted least-squares line on covariate; else a."""
    if groups is not None:
        sums = np.bincount(groups, weights=w * a)
        tot = np.bincount(groups, weights=w)
        with np.errstate(invalid='ignore', divide='ignore'):
            return a - (sums / tot)[groups]
    if covariate is not None:
        W = w.sum()
        c = covariate - (w * covariate).sum() / W
        m = a - (w * a).sum() / W
        den = (w * c * c).sum()
        return m - ((w * c * m).sum() / den) * c if den > 0 else m
    return a


def spearman_reading(x, y, chrom, position, block, *, groups=None, covariate=None, draws=DRAWS, seed=0, shift=True,
                     bootstrap=True, pearson=False):
    """Spatial reading of Spearman rho between x and y over objects (both finite), in genome order inside each
    chromosome. With groups (category codes) or covariate, rho is that of the residuals after removing the category
    means or a least-squares line from both (feature_association's residual lines). Shift: y (its residual) rotated
    along each chromosome's objects, x fixed. Bootstrap: arm blocks, the residuals refitted with the multiplicities as
    weights in each draw. Returns rho_block_low/high (none when more than TAIL of the draws have no rho: a quantity
    held by too few blocks), block_draws_valid, n_blocks, p_perm and the shift null of rho; with `pearson`, also
    Pearson r of the same values (residuals) on the same shifts and draws: p_perm_pearson, pearson_block_low/high."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    chrom = np.asarray(chrom).astype(str)
    position = np.asarray(position, dtype=np.int64)
    ok = np.isfinite(x) & np.isfinite(y)
    if covariate is not None:
        covariate = np.asarray(covariate, float)
        ok &= np.isfinite(covariate)
    order = np.lexsort((position[ok], chrom[ok]))
    x, y, chrom, position, block = x[ok][order], y[ok][order], chrom[ok][order], position[ok][order], np.asarray(block)[ok][order]
    groups = None if groups is None else np.unique(np.asarray(groups)[ok][order], return_inverse=True)[1]
    covariate = None if covariate is None else covariate[ok][order]
    out = dict(n_blocks=0, rho_block_low=np.nan, rho_block_high=np.nan, block_draws_valid=0)
    if pearson:
        out.update(p_perm_pearson=np.nan, pearson_block_low=np.nan, pearson_block_high=np.nan)
    if len(x) < 3:
        out.update(_tails(np.nan, np.zeros(0), 'rho'))
        return out
    one = np.ones(len(x))
    ex, ey = _wresidual(x, one, groups, covariate), _wresidual(y, one, groups, covariate)
    sx, sy = Sorted(ex), Sorted(ey)
    rx = np.empty(len(x)); rx[sx.order] = _wranks(sx, one)
    ry = np.empty(len(y)); ry[sy.order] = _wranks(sy, one)
    rho = _wpearson(rx, ry, one)
    r = _wpearson(ex, ey, one) if pearson else np.nan
    if shift and np.isfinite(rho):
        rot = Rotation(chrom, position)
        srcs = list(rot.draws(draws, seed))
        null = np.array([_wpearson(rx, ry[src], one) for src in srcs])
        out.update(_tails(rho, null, 'rho'))
        if pearson and np.isfinite(r):
            out['p_perm_pearson'] = _tails(r, np.array([_wpearson(ex, ey[src], one) for src in srcs]), 'r')['p_perm']
    else:
        out.update(_tails(np.nan, np.zeros(0), 'rho'))
    if bootstrap and np.isfinite(rho):
        out['n_blocks'] = int(len(np.unique(block)))
        if out['n_blocks'] >= 2:
            rhos, rs = [], []
            residual = groups is not None or covariate is not None
            for w in block_weights(block, draws, seed):
                if residual:
                    vx, vy = _wresidual(x, w, groups, covariate), _wresidual(y, w, groups, covariate)
                    bx, by = Sorted(vx), Sorted(vy)
                else:
                    vx, vy, bx, by = ex, ey, sx, sy
                wx = np.empty(len(x)); wx[bx.order] = _wranks(bx, w[bx.order])
                wy = np.empty(len(y)); wy[by.order] = _wranks(by, w[by.order])
                rhos.append(_wpearson(wx, wy, w))
                if pearson:
                    rs.append(_wpearson(vx, vy, w))
            # a draw without the few blocks that hold one side of a sparse quantity (a 0/1 y with one 1) has no rho;
            # the draws left all hold it, so their interval is conditioned on it and leaves the estimate (e.g. rho
            # 0.039, interval 0.035 to 0.073, one 1 among 600 objects): more than TAIL of the draws undefined, no interval
            valid = int(np.isfinite(np.asarray(rhos, float)).sum())
            out['block_draws_valid'] = valid
            if valid >= (1 - TAIL) * len(rhos):
                out['rho_block_low'], out['rho_block_high'] = interval(rhos)
                if pearson:
                    out['pearson_block_low'], out['pearson_block_high'] = interval(rs)
    return out


def off_centre(rows, what=lambda r: r.get('class_a', '')):
    """Card lines for test rows whose permutation null is off centre (|perm_z_mean| > 1, in sd of the N(0, 1) that p
    assumes): the rotation keeps each chromosome's class share, so whole chromosomes that differ in both sides move the
    null, and p_perm then reads the association within chromosomes (method note genomic_objects_not_independent)."""
    off = [r for r in rows if r.get('perm_z_mean') is not None and np.isfinite(r['perm_z_mean']) and abs(r['perm_z_mean']) > 1]
    why = ('whole chromosomes differ in both sides (an axis or a whole-chromosome change), so p_perm reads the '
           'association within chromosomes; report it as that, with the block interval, and p beside it')
    if len(off) > 3:
        return [f'{len(off)} of {len(rows)} tests have an off-centre permutation null (|perm_z_mean| > 1: '
                + ', '.join(f'{what(r)} {r["perm_z_mean"]:+.1f}' for r in off[:12]) + (', ...' if len(off) > 12 else '')
                + f'): {why}']
    return [f'{what(r)}: the permutation null is off centre (perm_z_mean {r["perm_z_mean"]:+.2f}, z {r.get("z", np.nan):+.2f}): '
            f'{why} (p_perm {r.get("p_perm", np.nan):.3g})' for r in off]


NOTE = 'genomic_objects_not_independent'


def method_flags(rows, what=lambda r: r.get('class_a', '')):
    """facts['method_flags'] for the card's method-note line (core appends them to that line): the rows whose
    permutation null is off centre (|perm_z_mean| > 1, a library convention), named with their shift, and what to
    check (C4: no order of reporting). {} when no row is off centre."""
    off = [r for r in rows if r.get('perm_z_mean') is not None and np.isfinite(r['perm_z_mean']) and abs(r['perm_z_mean']) > 1]
    if not off:
        return {}
    named = ', '.join(f'{what(r)} {r["perm_z_mean"]:+.2f}' for r in off[:4]) + (f' and {len(off) - 4} more' if len(off) > 4 else '')
    return {NOTE: [f'off-centre permutation null (perm_z_mean {named}; |perm_z_mean| > 1: a library convention, not a '
                   'field standard): whole chromosomes shift in both sides; check the compartment axis (which '
                   'eigenvector tracks GC, per chromosome) and whole-chromosome changes; p_perm reads the association '
                   'within chromosomes']}


def headline(kind, draws, blocks_kind, p='p', unit='objects'):
    """The card note: the field's usual test first, what the permutation keeps and breaks, which to report."""
    return (f'{p} is the field\'s usual test and counts {unit} as independent. Beside it, permutation test preserving '
            f'genomic position (regioneR-style circular shift; {kind}): p_perm = the same statistic against {draws} '
            f'shifts along each chromosome (keeps both sides\' own structure and the {unit}\' positions; breaks only '
            f'their alignment), floor {shift_floor(draws):.3g}; block-bootstrap interval (ENCODE GSC kind): '
            f'*_block_low/high = 95 % interval from resampling {blocks_kind} with replacement. When {p} and p_perm '
            f'disagree on significance report p_perm and say so: neighbouring {unit} are not independent. '
            'perm_z_sd above 1 is how much neighbour dependence widens the null that p assumes.')

"""Contact rectangles of named window pairs, with whole-chromosome cis and chromosome-pair trans backgrounds.

An explicit mask excludes its bins from each main reading, including the expected and the map total. The own-pixel
O/E beside it uses the same choice of expected source per pair. Named flanked intervals also give within-chromosome
flank rectangles and, for small landmark classes, core and expanded rectangles between chromosomes.
"""
import itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cooler
import cooltools
import h5py
import numpy as np
import pandas as pd

from _hic import (Timer, _bare, balanced_total, linked_respelled, read_job, read_mask, read_weights, scope_of,
                  select_chroms, weight_attrs, weight_factors, weight_ignore_diags, write_result)
from common_mask import empty_rows
from _loops import local_ring, masked_oe_sums

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
CIS_ONLY = 'the weight balances cis only: the trans boxes have no balanced share; weight=NONE reads the stored values'
NEAR_DIAGONAL = 'the box lies within twice its side of the diagonal'
NO_OTHER = 'no other chromosome has pixels at this distance'
NO_PIXELS = 'no finite pixel in the box'
MASK_CUT = 0.25


def read_bed(path):
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    frame = pd.read_csv(path, sep='\t', header=0 if header else None, comment='#')
    if header:
        frame.columns = [str(c).lower() for c in frame.columns]
        name = frame['name'] if 'name' in frame.columns else None
        frame = frame[['chrom', 'start', 'end']].assign(name=name)
    else:
        frame = frame.iloc[:, :4] if frame.shape[1] >= 4 else frame.iloc[:, :3]
        frame.columns = ['chrom', 'start', 'end', 'name'][:frame.shape[1]]
    if 'name' not in frame.columns or frame['name'].isna().all():
        frame['name'] = [f'{c}:{s}-{e}' for c, s, e in frame[['chrom', 'start', 'end']].itertuples(index=False)]
    return frame.astype({'chrom': str, 'start': np.int64, 'end': np.int64, 'name': str})


def read_pairs(path):
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    frame = pd.read_csv(path, sep='\t', header=0 if header else None, comment='#')
    if not header:
        cols = BEDPE + ['name', 'class'][:max(0, frame.shape[1] - 6)]
        frame = frame.iloc[:, :len(cols)]
        frame.columns = cols
    frame = frame.assign(**{'name': frame['name'] if 'name' in frame.columns else
                            [f'pair{k + 1}' for k in range(len(frame))],
                            'class': frame['class'] if 'class' in frame.columns else 'pairs'})
    return frame[BEDPE + ['name', 'class']].astype({'chrom1': str, 'chrom2': str, 'start1': np.int64, 'end1': np.int64,
                                                    'start2': np.int64, 'end2': np.int64})


def chrom_of(name, names):
    if name in names:
        return name
    by_bare = {_bare(n): n for n in names}
    return by_bare.get(_bare(name))


def build_pairs(job, p, clr, chroms, notes):
    """Rows: class, name, the two windows, and for flanked intervals the role (core, left_flank, ...)."""
    names = list(clr.chromnames)
    sizes = clr.chromsizes
    rows = []
    if job['inputs'].get('pairs'):
        for r in read_pairs(job['inputs']['pairs']).itertuples(index=False):
            rows.append(dict(**{'class': str(getattr(r, '_7')), 'name': str(r.name), 'interval': ''},
                             chrom1=r.chrom1, start1=r.start1, end1=r.end1, chrom2=r.chrom2, start2=r.start2, end2=r.end2))
    flanked = job['inputs'].get('flanked') or {}
    rows += flank_pairs(flanked, p['flank_bp'], 1, names, chroms, sizes, notes)
    if p['ends_bp']:
        rows += end_pairs(int(p['ends_bp']), chroms, sizes, notes)
    if not rows:
        raise ValueError('give pairs= (a BEDPE), flanked= ({class: BED}) or ends_bp')
    return on_chroms(pd.DataFrame(rows), names, chroms, notes)


def flank_pairs(flanked, fixed, multiple, names, chroms, sizes, notes):
    """Generate flank rectangles and the trans rectangles of classes with at most two intervals per scoped chromosome on average."""
    rows = []
    for cls, path in flanked.items():
        landmarks = []

        def add(role, name, interval, a, b):
            if a[2] > a[1] and b[2] > b[1]:
                rows.append({'class': f'{cls}:{role}', 'name': name, 'interval': interval,
                             **dict(zip(BEDPE, (*a, *b)))})

        for iv in read_bed(path).itertuples(index=False):
            c = chrom_of(iv.chrom, names)
            if c is None or c not in chroms:
                continue
            w = max(1, round((fixed if fixed is not None else iv.end - iv.start) * multiple))
            core = (c, int(iv.start), int(iv.end))
            left = (c, max(0, int(iv.start) - w), int(iv.start))
            right = (c, int(iv.end), min(int(sizes[c]), int(iv.end) + w))
            interval = f'{c}:{iv.start}-{iv.end}'
            for role, (a, b) in {'core': (core, core), 'left_flank': (left, left), 'right_flank': (right, right),
                                 'across_flanks': (left, right), 'core_to_left_flank': (core, left),
                                 'core_to_right_flank': (core, right)}.items():
                add(role, iv.name, interval, a, b)
            landmarks.append((iv.name, core, (c, left[1], right[2])))
        if len(landmarks) > 2 * len(chroms):
            notes.append(f'landmark pairs: {cls} has {len(landmarks)} intervals over {len(chroms)} chromosomes. '
                         'For specific trans pairs, give a BEDPE as pairs=')
            continue
        for (name_a, a, wide_a), (name_b, b, wide_b) in itertools.combinations(landmarks, 2):
            if a[0] != b[0]:
                name = f'{name_a}~{name_b}'
                add('core_trans', name, '', a, b)
                add('with_flanks_trans', name, '', wide_a, wide_b)
    return rows


def kb(bp):
    return f'{bp / 1e3:.3g} kb'


def flank_basis(table, width):
    if width is None:
        return 'flank width: each interval’s own length, with half and double that length in flanks_by_width.tsv'
    core = table[table['class'].str.endswith(':core')]
    parts = []
    for cls, g in core.groupby(core['class'].str.rsplit(':', n=1).str[0], sort=False):
        lengths = g.end1 - g.start1
        parts.append(f'{cls} {width / lengths.max():.2g}x–{width / lengths.min():.2g}x')
    return f'flank width: {kb(width)} (' + ', '.join(parts) + ')'


def masked_basis(classes, common):
    lines = []
    if common:
        lines.append('mask given: oe, oe_over_corners, per_million and flank strength read the common pixels. '
                     'oe_own_pixels gives the O/E using this map’s own pixels')
    rows = classes.set_index(['class', 'contact'])
    for r in classes.to_dict('records'):
        cls, share = r['class'], r['masked_share']
        if r['contact'] == 'trans' and cls.endswith(':core_trans') and share >= MASK_CUT:
            wide = cls.removesuffix(':core_trans') + ':with_flanks_trans'
            if (wide, 'trans') in rows.index:
                expanded = rows.loc[(wide, 'trans')]
                lines.append(f'masked core: {cls} O/E {r["oe"]:.3g}, {share:.0%} masked. '
                             f'{wide} O/E {expanded.oe:.3g}, {expanded.masked_share:.0%} masked')
        elif share >= MASK_CUT and r['show_on_page'] == 'yes':
            lines.append(f'masked pixels: {cls} ({r["contact"]}) has {share:.0%} masked pixels')
    return lines


def self_share_basis(pairs):
    lines = []
    for (cls, contact), group in pairs.groupby(['class', 'contact'], sort=False):
        other = group.expected_source.eq('other_chromosomes').sum()
        if other:
            missing = group[group.oe.isna()]
            detail = f'; {len(missing)} have no O/E: {empty_reason(missing, "oe")}' if len(missing) else ''
            lines.append(f'settled: {cls} ({contact}), {other} of {len(group)} pairs use other chromosomes{detail}')
    return lines


def corner_basis(classes):
    """The fact under the main line where corner pixels fell across the diagonal: per class, the pixels left out of its
    corner blocks against those read. No sentence where none fell."""
    c = classes[classes.n_corner_across_diagonal.gt(0)] if 'n_corner_across_diagonal' in classes else classes.iloc[:0]
    if not len(c):
        return ''
    return ('corner blocks across the diagonal (mirrors of the box\'s own side, left out of oe_over_corners): '
            + '; '.join(f'{r["class"]} {int(r.n_corner_across_diagonal):,} pixels left out, {int(r.n_corner_pixels):,} '
                        'read' for _, r in c.iterrows()))


def scope_why(clr, weight, scope, balance_scope):
    """Why per_million reads this scope (facts per_million_scope_why)."""
    if not weight:
        return 'weight NONE: stored values and total on the same unmasked cis and trans pixels'
    if scope == 'cis_trans':
        return f'the weight {weight!r} was fitted genome-wide: the balanced total holds cis and trans contacts'
    if balance_scope == 'cis-only':
        return ('balance_scope=cis-only: every map of the call is read with per-chromosome weights (hicrun sets it when '
                'one map has only cis-only weights), so every per_million of the call is over cis contacts')
    if weight_attrs(clr, weight).get('cis_only'):
        return f'the weight {weight!r} was fitted per chromosome (cooler balance --cis-only): it balances cis only'
    return f'the weight {weight!r} is a Juicer per-chromosome vector: it balances cis only'


def scope_basis(scope, weight):
    """The fact under the main line when per_million reads the cis total only."""
    if scope != 'cis':
        return ''
    return (f'per_million reads each box\'s balanced contacts over the map\'s balanced cis contacts: the weight {weight!r} '
            'balances cis only (cooler balance --cis-only, or a Juicer per-chromosome vector), so the trans boxes have '
            'no per_million and no oe')


def end_pairs(e, chroms, sizes, notes):
    """The end pairs of ends_bp = e: chromosome_ends (cis, left x right end of one chromosome) and chromosome_ends_trans."""
    rows = []
    ends = [(c, 0, min(e, int(sizes[c])), 'left') for c in chroms] + \
           [(c, max(0, int(sizes[c]) - e), int(sizes[c]), 'right') for c in chroms]
    for c in chroms:
        if 2 * e > int(sizes[c]):
            notes.append(f'{c}: its two end windows of {e} bp overlap (length {int(sizes[c])} bp); its cis pair is left out')
            continue
        rows.append({'class': 'chromosome_ends', 'name': c, 'interval': '', 'chrom1': c, 'start1': 0, 'end1': e,
                     'chrom2': c, 'start2': int(sizes[c]) - e, 'end2': int(sizes[c])})
    for a, b in itertools.combinations(ends, 2):
        if a[0] != b[0]:
            rows.append({'class': 'chromosome_ends_trans', 'name': f'{a[0]}:{a[3]}~{b[0]}:{b[3]}', 'interval': '',
                         'chrom1': a[0], 'start1': a[1], 'end1': a[2], 'chrom2': b[0], 'start2': b[1], 'end2': b[2]})
    return rows


def ends_by_side(table):
    """The chromosome_ends_trans class pooled over every end combination (all) and for each one (left_left, left_right,
    right_right: the two windows' ends, either order), from the pair rows already measured."""
    t = table[table['class'].eq('chromosome_ends_trans')] if len(table) else table
    if not len(t):
        return pd.DataFrame()
    side = lambda name: '_'.join(sorted(x.rsplit(':', 1)[1] for x in name.split('~')))
    t = t.assign(end_sides=t.name.map(side))
    parts = [class_rows(t).assign(end_sides='all')]
    parts += [class_rows(g).assign(end_sides=k) for k, g in t.groupby('end_sides', sort=True)]
    return pd.concat(parts, ignore_index=True)

def end_widths(e, res):
    """The widths ends_by_width.tsv and flanks_by_width.tsv read: half, the call's own and double ends_bp (flank_bp),
    the half on whole bins."""
    return sorted({max(res, int(round(e / 2 / res)) * res), e, 2 * e})


def on_chroms(frame, names, chroms, notes):
    """The pairs with both windows on the chosen chromosomes (map names), the others counted in a note."""
    frame['chrom1'] = [chrom_of(c, names) for c in frame.chrom1]
    frame['chrom2'] = [chrom_of(c, names) for c in frame.chrom2]
    off = frame.chrom1.isin(chroms) & frame.chrom2.isin(chroms)
    if (~off).any():
        notes.append(f'{int((~off).sum())} pairs are off the chosen chromosomes and are left out')
    return frame[off].reset_index(drop=True)


def corners(r, clr, bal, min_diag, e_of):
    """(O, E, pixels, pixels across the diagonal) of the box's four corner blocks: the window widened by the box's side
    on every side (within the chromosomes), without every row and column the box takes; on one chromosome the pixels
    under ignore_diags and those across the diagonal (mirrors of the box's own side) are left out. e_of(rows, cols)
    gives the expected at the window's pixels (genome bin ids)."""
    (lo1, hi1), (lo2, hi2) = clr.extent((r.chrom1, int(r.start1), int(r.end1))), clr.extent((r.chrom2, int(r.start2), int(r.end2)))
    s1, s2 = hi1 - lo1, hi2 - lo2
    c1, c2 = clr.extent(r.chrom1), clr.extent(r.chrom2)
    w1 = (max(c1[0], lo1 - s1), min(c1[1], hi1 + s1))
    w2 = (max(c2[0], lo2 - s2), min(c2[1], hi2 + s2))
    res = int(clr.binsize)
    span = lambda chrom, c, w: (chrom, (w[0] - c[0]) * res, min((w[1] - c[0]) * res, int(clr.chromsizes[chrom])))
    m = np.asarray(bal.fetch(span(r.chrom1, c1, w1), span(r.chrom2, c2, w2)), float)
    rows, cols = np.arange(*w1), np.arange(*w2)
    inner = (lo1 - w1[0], hi1 - w1[0], lo2 - w2[0], hi2 - w2[0])
    ring = local_ring(m.shape, inner, geometry='corners')
    across = 0
    if r.chrom1 == r.chrom2:
        flipped = r.start1 > r.start2            # the box as the upper triangle: rows the earlier window
        near = local_ring(m.shape, inner, geometry='corners', diag_offset=int(w2[0] - w1[0])) if not flipped else \
            local_ring(m.T.shape, inner[2:] + inner[:2], geometry='corners', diag_offset=int(w1[0] - w2[0])).T
        across = int((ring & ~near).sum())
        ring = near & (np.abs(rows[:, None] - cols[None, :]) >= min_diag)
    e = e_of(rows, cols)
    if r.expected_source == 'other_chromosomes' and (ring & np.isfinite(m) & (~np.isfinite(e) | (e <= 0))).any():
        return np.nan, np.nan, 0, across
    with np.errstate(invalid='ignore', divide='ignore'):
        o, ex = masked_oe_sums(m / e, e, ring)
    return float(o), float(ex), int((ring & np.isfinite(m) & np.isfinite(e)).sum()), across


def masked_cooler(clr, weight, bad, path):
    """A read-only view of the input pixels with multiplicative weights carrying the desired bin mask."""
    linked_respelled(clr.uri, {}, path)
    factors = weight_factors(clr, weight) if weight else np.ones(len(bad))
    factors[bad | ~np.isfinite(factors)] = np.nan
    with h5py.File(path, 'r+') as handle:
        handle['bins'].create_dataset('region_pair_weight', data=factors)
    return cooler.Cooler(str(path))


def expectations(clr, chroms, weight, min_diag, nproc, trans):
    view = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms], 'name': chroms})
    col = 'balanced.sum' if weight else 'count.sum'
    # Both jobs stream the stored pixels. Keep their combined workers within the job's allocation.
    if trans and nproc > 1:
        with ThreadPoolExecutor(2) as pool:
            trans_job = pool.submit(cooltools.expected_trans, clr, view_df=view, clr_weight_name=weight,
                                    nproc=nproc // 2)
            cis = cis_expectation(clr, view, weight, min_diag, nproc - nproc // 2)
            inter = trans_job.result()
    else:
        cis = cis_expectation(clr, view, weight, min_diag, nproc)
        inter = cooltools.expected_trans(clr, view_df=view, clr_weight_name=weight, nproc=1) if trans else None
    cis = cis[cis.region1.eq(cis.region2)]
    sums = cis.groupby('dist')[[col, 'n_valid']].sum()
    own, other = {}, {}
    for chrom, g in cis.groupby('region1'):
        g = g.set_index('dist')
        own[chrom] = (g[col] / g.n_valid.where(g.n_valid > 0)).to_numpy()
        rest = sums.subtract(g[[col, 'n_valid']], fill_value=0)
        other[chrom] = (rest[col] / rest.n_valid.where(rest.n_valid > 0)).to_numpy()
    between = {}
    if inter is not None:
        for r in inter.rename(columns={col: 'sum_'}).itertuples(index=False):
            between[frozenset((r.region1, r.region2))] = (float(r.sum_), int(r.n_valid))
    return own, other, between


def cis_expectation(clr, view, weight, min_diag, nproc):
    return cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=min_diag,
                                 smooth=False, aggregate_smoothed=False, nproc=nproc)


def pair_geometry(r, clr, min_diag):
    """Weighted mean of the fraction of each distance's upper triangle occupied by the rectangle.

    Compute the support from the genomic bin grid before either map's weights or the explicit mask are applied.
    """
    a = (r.chrom1, int(r.start1), int(r.end1))
    b = (r.chrom2, int(r.start2), int(r.end2))
    if a[0] != b[0]:
        return 'own', np.nan
    lo, hi = clr.extent(a)
    left, right = clr.extent(b)
    chrom_lo, chrom_hi = clr.extent(a[0])
    length = chrom_hi - chrom_lo
    far = max(hi - left, right - lo) - 1
    d = np.arange(min_diag, far + 1)
    forward = np.maximum(0, np.minimum(hi, right - d) - np.maximum(lo, left - d))
    reverse = np.maximum(0, np.minimum(right, hi - d) - np.maximum(left, lo - d))
    drawn = forward + np.where(d > 0, reverse, 0)
    # The two orientations describe the same stored pixel when both endpoints fall in the overlap.
    shared = max(0, min(hi, right) - max(lo, left))
    unique = drawn - np.where(d > 0, np.maximum(0, shared - d), 0)
    share = float(np.sum(drawn * unique / (length - d)) / drawn.sum()) if drawn.sum() else np.nan
    return ('other_chromosomes' if share >= 0.5 else 'own'), share


def measure_box(r, clr, matrix, min_diag, expected, total, scope):
    a = (r.chrom1, int(r.start1), int(r.end1))
    b = (r.chrom2, int(r.start2), int(r.end2))
    m = np.asarray(matrix.fetch(a, b), float)
    ia, jb = np.arange(*clr.extent(a)), np.arange(*clr.extent(b))
    own, other, between = expected
    cis = r.chrom1 == r.chrom2
    if cis:
        distance = np.abs(ia[:, None] - jb[None, :])
        geometry = distance >= min_diag
        background = (other if r.expected_source == 'other_chromosomes' else own)[r.chrom1]

        def expected_at(rows, cols):
            return background[np.abs(rows[:, None] - cols[None, :])]
    else:
        geometry = np.ones(m.shape, bool)
        summed, count = between.get(frozenset((r.chrom1, r.chrom2)), (np.nan, 0))
        mean = summed / count if count else np.nan

        def expected_at(rows, cols):
            return np.full((len(rows), len(cols)), mean)
    good = geometry & np.isfinite(m)
    obs = float(m[good].sum()) if good.any() else np.nan
    background_pixels = expected_at(ia, jb)
    bg = background_pixels[good]
    ex, reason = np.nan, ''
    if not cis and scope == 'cis':
        reason = CIS_ONLY
        obs = np.nan
    elif not good.any():
        reason = NO_PIXELS
    elif r.expected_source == 'other_chromosomes' and not (np.isfinite(bg) & (bg > 0)).all():
        reason = NO_OTHER
    elif not np.isfinite(bg).all() or not bg.sum() > 0:
        reason = 'the expected has no positive sum'
    else:
        ex = float(bg.sum())
    # A mirrored cis pixel is counted once if both orientations lie inside the box.
    share_pixels = good
    if cis:
        mirrored = (ia[:, None] > jb[None, :]) & np.isin(ia, jb)[:, None] & np.isin(jb, ia)[None, :]
        share_pixels = good & ~mirrored
    share_obs = float(m[share_pixels].sum()) if np.isfinite(obs) else np.nan
    share_exp = float(background_pixels[share_pixels].sum()) if np.isfinite(ex) else np.nan
    oe = obs / ex if ex > 0 else np.nan
    self_share = r.expected_self_share if cis else obs / summed if summed > 0 else np.nan
    co, ce, nc, across = corners(r, clr, matrix, min_diag, expected_at) if cis or scope != 'cis' else (np.nan, np.nan, 0, 0)
    if not reason and not (ce > 0 and co > 0):
        if r.expected_source == 'other_chromosomes' and not np.isfinite(ce):
            corner_reason = NO_OTHER
        else:
            corner_reason = NEAR_DIAGONAL if not nc and across else 'no positive corner background'
    else:
        corner_reason = reason
    return {'class': getattr(r, '_0'), 'name': r.name, 'interval': r.interval, **{c: getattr(r, c) for c in BEDPE},
            'contact': 'cis' if cis else 'trans',
            'separation_bp': int(abs((b[1] + b[2]) // 2 - (a[1] + a[2]) // 2)) if cis else np.nan,
            'n_pixels': int(good.sum()), 'n_box': int(geometry.sum()), 'n_masked': int((geometry & ~good).sum()),
            'observed': obs, 'expected': ex, 'oe': oe, 'oe_why_empty': reason,
            'expected_source': r.expected_source, 'expected_self_share': self_share, 'stored': obs,
            'corner_observed': co, 'corner_expected': ce, 'n_corner_pixels': nc, 'n_corner_across_diagonal': across,
            'oe_over_corners': oe / (co / ce) if ce > 0 and co > 0 else np.nan,
            'oe_over_corners_why_empty': corner_reason,
            'per_million': share_obs / total * 1e6 if total else np.nan,
            'per_million_why_empty': CIS_ONLY if not cis and scope == 'cis' else NO_PIXELS if not good.any() else
                                    'no map contacts in scope' if not total else '',
            'expected_per_million': share_exp / total * 1e6 if total else np.nan}


def with_flank_strength(table, res, min_diag):
    """Attach the Galazka contrast on across-flank rows using the observed flank squares."""
    table['flank_strength'] = np.nan
    table['flank_strength_why_empty'] = ''
    roles = ['across_flanks', 'left_flank', 'right_flank']
    selected = table['class'].str.rsplit(':', n=1).str[-1].isin(roles) & table.interval.ne('')
    flanks = table[selected].copy()
    if flanks.empty:
        return
    flanks[['group', 'role']] = flanks['class'].str.rsplit(':', n=1, expand=True)
    wide = flanks.pivot_table(index=['group', 'name', 'interval'], columns='role', values='observed', aggfunc='first')
    wide = wide.reindex(columns=roles)
    across = flanks[flanks.role.eq('across_flanks')]
    idx = pd.MultiIndex.from_frame(across[['group', 'name', 'interval']])
    squares = (wide.left_flank + wide.right_flank).reindex(idx).to_numpy()
    scores = np.divide(across.observed.to_numpy() * 4, squares, out=np.full(len(across), np.nan), where=squares > 0)
    table.loc[across.index, 'flank_strength'] = scores
    left = (across.end1 - 1) // res - across.start1 // res + 1
    right = (across.end2 - 1) // res - across.start2 // res + 1
    for index, score, n_left, n_right in zip(across.index, scores, left, right):
        narrow = [f'{side} {n} bins' for side, n in [('left', n_left), ('right', n_right)] if n <= min_diag]
        if narrow:
            table.loc[index, 'flank_strength'] = np.nan
            table.loc[index, 'flank_strength_why_empty'] = (
                f'resolution too coarse for the flank squares ({", ".join(narrow)}): '
                f'need at least {min_diag + 1} bins at ignore_diags={min_diag}')
        elif not np.isfinite(score):
            table.loc[index, 'flank_strength_why_empty'] = (
                'no readable across-flank box or positive denominator in the flank squares')


def empty_reason(group, column):
    return '; '.join(dict.fromkeys(reason for reason in group[f'{column}_why_empty'] if reason))


def class_rows(table):
    """Class O/E and local contrast only sum pairs that have both terms of the respective ratio."""
    classes = []
    for (cls, contact), g in table.groupby(['class', 'contact'], sort=False):
        good = g[g.oe.notna()]
        corners_read = good[good.oe_over_corners.notna()]
        sources = good.expected_source.unique() if len(good) else g.expected_source.unique()
        box = g.n_box.sum()
        oe = good.observed.sum() / good.expected.sum() if len(good) else np.nan
        corner_oe = (corners_read.observed.sum() / corners_read.expected.sum() /
                     (corners_read.corner_observed.sum() / corners_read.corner_expected.sum())
                     if len(corners_read) else np.nan)
        strength = g.flank_strength.median() if g.flank_strength.notna().any() else np.nan
        share = g.per_million.sum(min_count=1)
        self_counts = g[g.expected_self_share.notna() & g.n_box.gt(0)]
        self_share = (np.average(self_counts.expected_self_share, weights=self_counts.n_box)
                      if len(self_counts) else np.nan)
        classes.append({'class': cls, 'contact': contact, 'n_pairs': len(g), 'n_pairs_read': len(good),
                        'n_pairs_other_expected': int(g.expected_source.eq('other_chromosomes').sum()),
                        'n_pixels': int(g.n_pixels.sum()), 'masked_share': g.n_masked.sum() / box if box else np.nan,
                        'oe': oe, 'oe_median': good.oe.median() if len(good) else np.nan,
                        'expected_source': sources[0] if len(sources) == 1 else 'mixed',
                        'expected_self_share': self_share,
                        'oe_over_corners': corner_oe, 'n_corner_pixels': int(g.n_corner_pixels.sum()),
                        'n_corner_across_diagonal': int(g.n_corner_across_diagonal.sum()),
                        'per_million': share, 'observed_per_million_readable': good.per_million.sum(min_count=1),
                        'expected_per_million': good.expected_per_million.sum(min_count=1),
                        'flank_strength_median': strength, 'n_flank_strength': int(g.flank_strength.notna().sum()),
                        'oe_why_empty': '' if len(good) else empty_reason(g, 'oe'),
                        'oe_over_corners_why_empty': '' if len(corners_read) else empty_reason(g, 'oe_over_corners'),
                        'per_million_why_empty': '' if np.isfinite(share) else empty_reason(g, 'per_million'),
                        'flank_strength_why_empty': '' if np.isfinite(strength) else empty_reason(g, 'flank_strength')})
    return pd.DataFrame(classes)


def mark_page(classes):
    visible = classes.loc[classes.masked_share.ge(MASK_CUT), 'class']
    widened = {c.removesuffix(':core_trans') + ':with_flanks_trans' for c in visible if c.endswith(':core_trans')}
    show = ~classes['class'].str.endswith(':with_flanks_trans') | classes['class'].isin(widened)
    classes['show_on_page'] = np.where(show, 'yes', 'no')
    return classes


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    res = int(clr.binsize)
    if p['resolution'] is not None and res != int(p['resolution']):
        raise ValueError(f'the map has {res} bp bins, resolution {p["resolution"]} was asked')
    chroms = select_chroms(clr, p['chroms'])
    weight = None if str(p['weight']).upper() == 'NONE' else str(p['weight'])
    notes = []
    if weight is not None and weight not in clr.bins().columns:
        if str(job.get('map_normalization', '')).upper() != 'NONE':
            raise ValueError(f'the map has no weight column {weight!r}; weight=NONE reads the stored values')
        notes.append(f'the map has no {weight!r} column and its registration says the stored values are already normalized')
        weight = None
    if weight in {'KR', 'VC', 'VC_SQRT'}:
        raise KeyError(f'{weight} is a divisive weight. Expected calculations need a multiplicative column.')
    if weight is not None and p.get('balance_scope') == 'cis-only':
        _, weight_notes = read_weights(clr, weight, chroms, scope='cis-only')
        notes += weight_notes
    min_diag = int(p['ignore_diags']) if p['ignore_diags'] is not None else (weight_ignore_diags(clr, weight) if weight else 2)
    if min_diag < 0 or (p['flank_bp'] is not None and p['flank_bp'] <= 0):
        raise ValueError('ignore_diags must be nonnegative and flank_bp must be positive')
    pairs = build_pairs(job, p, clr, chroms, notes)
    if pairs.empty:
        raise ValueError('no pairs have both windows on the chosen chromosomes')
    scope = scope_of(clr, weight)
    nproc = int(job.get('nproc', 1))
    tmp = Path(job.get('tmp') or out)
    tmp.mkdir(parents=True, exist_ok=True)
    own_bad = ~np.isfinite(weight_factors(clr, weight)) if weight else empty_rows(clr) == 0
    mask_path = job['inputs'].get('mask')
    bad = own_bad | read_mask(mask_path, clr) if mask_path else own_bad
    trans = scope == 'cis_trans' and len(chroms) > 1

    def reader(mask, name):
        use, w = clr, weight
        if weight is None or not np.array_equal(mask, own_bad):
            use, w = masked_cooler(clr, weight, mask, tmp / f'{name}.cool'), 'region_pair_weight'
        expected = expectations(use, chroms, w, min_diag, nproc, trans)
        total = balanced_total(clr, chroms, weight, scope, ignore_diags=min_diag, bad=mask)
        return use.matrix(balance=w), expected, total

    primary = reader(bad, 'primary')
    own = reader(own_bad, 'own') if mask_path and not np.array_equal(bad, own_bad) else primary

    def box_geometry(frame):
        geometry = [pair_geometry(r, clr, min_diag) for r in frame.itertuples(index=False)]
        sources, shares = zip(*geometry)
        return frame.assign(expected_source=sources, expected_self_share=shares)

    def boxes(frame, read):
        mat, expected, total = read
        table = pd.DataFrame([measure_box(r, clr, mat, min_diag, expected, total, scope)
                              for r in frame.itertuples(index=False)])
        with_flank_strength(table, res, min_diag)
        return table, class_rows(table)

    pairs = box_geometry(pairs)
    table, classes = boxes(pairs, primary)
    if mask_path:
        own_table, own_classes = boxes(pairs, own) if own is not primary else (table, classes)
        for frame, original in ((table, own_table), (classes, own_classes)):
            frame['oe_own_pixels'] = original.oe
        classes['masked_share_own_pixels'] = own_classes.masked_share
        table['stored'] = own_table.observed
    mark_page(classes)
    by_side = ends_by_side(table)
    outputs = {'classes': classes, 'pairs': table}
    lines = self_share_basis(table) + masked_basis(classes, bool(mask_path))
    lines.extend(line for line in (corner_basis(classes), scope_basis(scope, weight)) if line)
    lines.extend(line for line in notes if line.startswith('landmark pairs:'))
    notes = [line for line in notes if not line.startswith('landmark pairs:')]
    if not by_side.empty:
        outputs['ends_by_side'] = by_side
        sides = by_side.loc[by_side.end_sides.ne('all'), 'oe'].dropna()
        if (sides < 1).any() and (sides > 1).any():
            lines.append('end sides: end combinations fall on both sides of O/E = 1. See ends_by_side.tsv')
    if p['ends_bp']:
        parts = []
        for e in end_widths(int(p['ends_bp']), res):
            rows = end_pairs(e, chroms, clr.chromsizes, [])
            if not rows:
                continue
            _, at = boxes(box_geometry(pd.DataFrame(rows)), primary)
            parts.append(at.assign(ends_bp=e))
        if parts:
            outputs['ends_by_width'] = pd.concat(parts, ignore_index=True)
        masked = []
        for chrom in chroms:
            size, width = int(clr.chromsizes[chrom]), int(p['ends_bp'])
            for start, end in {(0, min(width, size)), (max(0, size - width), size)}:
                lo, hi = clr.extent((chrom, start, end))
                share = bad[lo:hi].mean()
                if share > 0.5:
                    masked.append(f'{chrom}:{start}-{end} ({share:.0%})')
        if masked:
            lines.append('masked end windows: ' + ', '.join(masked))
    flanked = job['inputs'].get('flanked') or {}
    if flanked:
        fixed = p['flank_bp']
        parts = []
        widths = [(e, e, 1) for e in end_widths(fixed, res)] if fixed else [(x, None, x) for x in (0.5, 1, 2)]
        for value, bp, mult in widths:
            if (fixed and bp == fixed) or (fixed is None and mult == 1):
                at = classes[classes['class'].str.contains(':', regex=False)]
            else:
                rows = flank_pairs(flanked, bp, mult, list(clr.chromnames), chroms, clr.chromsizes, [])
                if not rows:
                    continue
                _, at = boxes(box_geometry(pd.DataFrame(rows)), primary)
                mark_page(at)
            parts.append(at.assign(flank_bp=value if fixed else np.nan, flank_multiple=value if fixed is None else np.nan))
        outputs['flanks_by_width'] = pd.concat(parts, ignore_index=True)
        lines.append(flank_basis(table, fixed))
    tables = {}
    for name, frame in outputs.items():
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.10g')
        tables[name] = path
    facts = dict(bin_size=res, chroms=chroms, weight=weight or 'NONE', min_diag=min_diag, n_pairs=len(table),
                 on_these_data=lines, per_million_total=primary[2], per_million_scope=scope,
                 per_million_scope_why=scope_why(clr, weight, scope, p.get('balance_scope')), seconds=timer.seconds(),
                 tool=f'cooltools {cooltools.__version__} expected_cis (whole chromosomes, unsmoothed) and expected_trans')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

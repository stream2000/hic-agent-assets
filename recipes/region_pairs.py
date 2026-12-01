"""region_pair_contacts: contacts between named pairs of windows in one map, cis and trans: O/E against the
chromosome's own distance expected, O/E against an expected pooled over chromosomes, how much of each expected is made
of the box's own pixels, the share of the whole map (whole-map scaling) and the flank strength A / ((B + C) / 4).

Pairs come from three places, any together:
- pairs: a BEDPE (chrom1 start1 end1 chrom2 start2 end2, optional name and class columns);
- flanked: named files {class: BED}; each interval gives its core (C), a left flank (L) and a right flank (R) of
  flank_bp, and the pairs core (C x C), left_flank (L x L), right_flank (R x R), across_flanks (L x R) and
  core_to_flanks (C x L plus C x R); flank_strength of the interval = A / ((B + C) / 4) with A = L x R, B = L x L,
  C = R x R (Galazka et al. 2016, Fig. 4C);
- ends_bp: the two end windows of every chromosome: chromosome_ends (left end x right end of one chromosome, cis) and
  chromosome_ends_trans (every end window x every end window of another chromosome).

Every box is the rectangle of the symmetric matrix fetched between its two windows (cooler matrix fetch), so a window
with itself is the full square; pixels with |i - j| < ignore_diags are left out of every sum.
- observed: the box's sum of balanced values (weight; NONE = the stored values), finite pixels only;
- expected (cis): the sum over the same pixels of the chromosome's expected at each pixel's diagonal (cooltools
  expected_cis, view = whole chromosomes, unsmoothed); oe = observed / expected;
- expected_pooled: the same with the expected pooled over the chosen chromosomes at each diagonal (sum of the
  chromosomes' balanced sums over the sum of their valid pixels); oe_pooled = observed / expected_pooled;
- expected_self_share: the part of the expected made of the box's own values: sum over the box's pixels of
  (the box's observed on that diagonal / the diagonal's valid pixels), over expected (cis); for trans the box's sum over
  the chromosome pair's sum. Near 1, the O/E is pulled to 1 whatever the contacts do (the expected is the box);
- trans: expected = the chromosome pair's mean (cooltools expected_trans) over the box's finite pixels;
- per_million: the box's stored values over all stored values with both bins on the chosen chromosomes, x 1e6.
A class row sums observed and expected over its pairs (oe = the aggregate, as a pileup), with the median pair O/E,
the summed per_million and the median flank strength. oe_why_empty and oe_pooled_why_empty say why a cell is empty by
definition (trans rows have no pooled expected; a box with no finite pixel has no O/E).

Outputs: pairs.tsv (every pair), classes.tsv (per class and contact), flanks.tsv (flanked: per interval A, B, C and
flank_strength), ends_by_width.tsv (the end classes at half, the call's own and double ends_bp), flanks_by_width.tsv
(the flanked classes at half, the call's own and double flank_bp).

With a mask (common_mask's masked_bins.tsv: the bins with no weight in any map of a comparison), every box is read
again with those bins left out too, against the same expected of this map: classes.tsv gains oe_common_mask and
masked_share_common_mask, and by_mask.tsv holds the class rows under each set of pixels (mask each: this map's own;
common)."""
import itertools
from concurrent.futures import ThreadPoolExecutor

import cooler
import cooltools
import numpy as np
import pandas as pd

from _hic import Timer, _bare, read_job, select_chroms, weight_ignore_diags, write_result

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']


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
    if flanked and not p['flank_bp']:
        raise ValueError('flanked needs flank_bp, the width of each flank')
    rows += flank_pairs(flanked, int(p['flank_bp'] or 0), names, chroms, sizes)
    if p['ends_bp']:
        rows += end_pairs(int(p['ends_bp']), chroms, sizes, notes)
    if not rows:
        raise ValueError('give pairs= (a BEDPE), flanked= ({class: BED}, with flank_bp) or ends_bp')
    return on_chroms(pd.DataFrame(rows), names, chroms, notes)


def flank_pairs(flanked, w, names, chroms, sizes):
    """The pairs of every flanked interval with flanks of w bp: core, left_flank, right_flank, across_flanks,
    core_to_left_flank and core_to_right_flank, each class named <flanked class>:<role>."""
    rows = []
    for cls, path in flanked.items():
        for iv in read_bed(path).itertuples(index=False):
            c = chrom_of(iv.chrom, names)
            if c is None or c not in chroms:
                continue
            core = (c, int(iv.start), int(iv.end))
            left = (c, max(0, int(iv.start) - w), int(iv.start))
            right = (c, int(iv.end), min(int(sizes[c]), int(iv.end) + w))
            parts = {'core': (core, core), 'left_flank': (left, left), 'right_flank': (right, right),
                     'across_flanks': (left, right), 'core_to_left_flank': (core, left),
                     'core_to_right_flank': (core, right)}
            for role, (a, b) in parts.items():
                if a[2] <= a[1] or b[2] <= b[1]:
                    continue
                rows.append({'class': f'{cls}:{role}', 'name': iv.name, 'interval': f'{c}:{iv.start}-{iv.end}',
                             'chrom1': a[0], 'start1': a[1], 'end1': a[2], 'chrom2': b[0], 'start2': b[1], 'end2': b[2]})
    return rows


def kb(bp):
    return f'{bp / 1e3:.3g} kb'


def flank_basis(table, widths, w):
    """The sentence of the flank_bp Across lines on this data: each flanked class's median interval length and each
    width as a multiple of it. Flanks up to about the interval's own length read the contacts across it; wider ones
    reach mostly into the neighbouring chromatin."""
    core = table[table['class'].astype(str).str.endswith(':core')]
    parts = []
    for cls, g in core.groupby(core['class'].str.rsplit(':', n=1).str[0], sort=False):
        length = float(np.median(g.end1 - g.start1))
        if length > 0:
            parts.append(f'{cls} intervals median {kb(length)} ({len(g)} intervals): flank_bp '
                         + ', '.join(f'{kb(e)} {e / length:.2g}x' + (' (main)' if e == w else '') for e in widths))
    if not parts:
        return ''
    return '; '.join(parts) + ' the interval: a claim about contacts across the interval rests on the width nearest 1x'


def read_mask(path, clr):
    """The mask input (common_mask's masked_bins.tsv: chrom, start, end) as a boolean over the map's bins. Its bins must
    lie on the map's bin grid (the same resolution)."""
    t = pd.read_csv(path, sep='\t')
    bad = np.zeros(int(clr.info['nbins']), bool)
    if not len(t):
        return bad
    res = int(clr.binsize)
    if (t.start % res).any() or ((t.end - t.start) > res).any():
        raise ValueError(f'mask: its bins are not this map\'s {res} bp bins; call common_mask at resolution={res}')
    names = list(clr.chromnames)
    for c, g in t.groupby('chrom', sort=False):
        name = chrom_of(str(c), names)
        if name is not None:
            bad[clr.offset(name) + (g.start.to_numpy() // res)] = True
    return bad


class Masked:
    """A matrix selector whose fetch leaves out (NaN) the rows and columns of the masked bins, beside the map's own."""

    def __init__(self, mat, clr, bad):
        self.mat, self.clr, self.bad = mat, clr, bad

    def fetch(self, a, b):
        m = np.array(self.mat.fetch(a, b), float)
        m[self.bad[slice(*self.clr.extent(a))], :] = np.nan
        m[:, self.bad[slice(*self.clr.extent(b))]] = np.nan
        return m


def mask_basis(classes, common, n_bins, step=0.01, most=6):
    """The sentence of the main line on this data with a mask given: per class, the masked share and the oe under the
    map's own pixels and under the common ones, the classes the mask moves most (a point of masked share or more)."""
    both = classes.merge(common, on=['class', 'contact'], suffixes=('', '_c'))
    moved = both[(both.masked_share_c - both.masked_share) >= step]
    moved = moved.assign(d=moved.masked_share_c - moved.masked_share).sort_values('d', ascending=False).head(most)
    lead = (f'mask given ({n_bins} bins): the O/E under this map\'s own pixels (oe, the main) and under the pixels every '
            'map of the mask\'s call has (oe_common_mask)')
    if not len(moved):
        return lead + ': the mask takes less than a point of any class\'s pixels here, so the two read the same pixels'
    parts = '; '.join(f'{r["class"]} ({r.contact}): masked {r.masked_share:.0%} own, {r.masked_share_c:.0%} common; oe '
                      f'{r.oe:.3g} own, {r.oe_c:.3g} common' for _, r in moved.iterrows())
    return (f'{lead}: {parts}. A change between maps read on each map\'s own pixels also compares pixels one map masks '
            'and another reads: where the change differs between oe and oe_common_mask (by_mask.tsv), it rests on those '
            'pixels; give the change under both')


def masked_basis(classes, cut=0.25):
    """The sentence of the main line on this data for boxes with many masked pixels (bins without a balancing weight,
    such as blacklisted or unmappable repeats): the O/E reads only the box's other pixels; per_million, from the stored
    values, keeps them. The cut, a quarter of the box, is a library choice: below it the unmasked part is most of the
    window. No sentence where no class reaches the cut."""
    m = classes[classes.masked_share >= cut] if 'masked_share' in classes else classes.iloc[:0]
    if not len(m):
        return ''
    parts = '; '.join(f'{r["class"]} ({r.contact}) {r.masked_share:.0%}' for _, r in m.iterrows())
    return (f'masked pixels: {parts} of the box\'s pixels have no balancing weight, so the O/E there reads only the '
            'box\'s other pixels; per_million counts the stored values of every pixel: read it beside oe, or widen the '
            'windows past the masked bins, before a claim about the whole window. Where the share differs between maps '
            'they mask different pixels, and a change of oe between them compares different parts of the box; to read '
            'every map on the same pixels, call common_mask over the maps of the comparison and give its '
            'masked_bins.tsv as mask=')

def self_share_basis(classes, cut=0.5):
    """The sentence of the main line on this data: the cis classes whose box is most of its own expected (share cut or
    more, such as the two ends of a chromosome), whose oe is held near 1 by construction and read on per_million, and
    the highest share of the others, read on oe. No sentence where no class is high: then oe is the reading and the
    sentence would change nothing. The same form in every map, so the maps' sentences merge."""
    cis = classes[classes.contact.eq('cis') & classes.expected_self_share.notna()]
    if not len(cis):
        return ''
    high, low = cis[cis.expected_self_share >= cut], cis[cis.expected_self_share < cut]
    rest = ((f'the other cis class{"es" if len(low) > 1 else ""}' if len(high) else 'every cis class')
            + f' {low.expected_self_share.max():.2f} or less, read on oe' if len(low) else '')
    if not len(high):
        return ''
    return ('expected_self_share: ' + '; '.join(f'{r["class"]} {r.expected_self_share:.2f}' for _, r in high.iterrows())
            + ': the box is most of its own expected, so its oe is held near 1 by construction and per_million is the '
            'reading there' + (f'; {rest}' if rest else ''))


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
    return why_empty(pd.concat(parts, ignore_index=True))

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


def measure_box(r, clr, bal, raw, min_diag, col_sum, per_chrom, pooled, pooled_avg, trans_exp, total):
    """One pair's row: observed, expected, oe, the pooled reading, the self share, stored and per_million."""
    a, b = (r.chrom1, int(r.start1), int(r.end1)), (r.chrom2, int(r.start2), int(r.end2))
    m = np.asarray(bal.fetch(a, b), float)
    s = np.asarray(raw.fetch(a, b), float)
    ia = np.arange(*clr.extent(a))
    jb = np.arange(*clr.extent(b))
    row = {'class': getattr(r, '_0'), 'name': r.name, 'interval': r.interval, **{c: getattr(r, c) for c in BEDPE}}
    if r.chrom1 == r.chrom2:
        d = np.abs(ia[:, None] - jb[None, :])
        keep = np.isfinite(m) & (d >= min_diag)
        e_tab = per_chrom[r.chrom1]
        e_avg = (e_tab[col_sum] / e_tab['n_valid'].replace(0, np.nan)).reindex(np.arange(d.max() + 1)).to_numpy()
        e = e_avg[d]
        keep &= np.isfinite(e)
        dd = d[keep]
        box_by_d = np.bincount(dd, weights=m[keep], minlength=d.max() + 1)
        nvalid = e_tab['n_valid'].reindex(np.arange(d.max() + 1)).to_numpy(float)
        # each pixel's expected sums the diagonal's values over its valid pixels, both triangles of the symmetric
        # matrix counted once in expected_cis (upper triangle); the box's own share on a diagonal is its upper-triangle
        # part: a rectangle off the diagonal is upper-triangle as fetched, a square counts its pixels twice
        own = box_by_d / np.where((np.arange(len(box_by_d)) > 0) & (a == b), 2.0, 1.0)
        self_part = float(np.sum((own / nvalid)[dd]))
        e_pool = np.array([pooled_avg.get(int(x), np.nan) for x in range(d.max() + 1)])[d]
        n_pool = pooled['n_valid'].reindex(np.arange(d.max() + 1)).to_numpy(float)
        keep_p = keep & np.isfinite(e_pool)
        obs = float(m[keep].sum())
        expd = float(e[keep].sum())
        row.update(contact='cis', separation_bp=int(abs((b[1] + b[2]) // 2 - (a[1] + a[2]) // 2)),
                   n_pixels=int(keep.sum()), n_box=int((d >= min_diag).sum()),
                   n_masked=int(((d >= min_diag) & ~np.isfinite(m)).sum()), observed=obs, expected=expd,
                   oe=obs / expd if expd > 0 else np.nan,
                   expected_pooled=float(e_pool[keep_p].sum()),
                   oe_pooled=float(m[keep_p].sum() / e_pool[keep_p].sum()) if e_pool[keep_p].sum() > 0 else np.nan,
                   expected_self_share=self_part / expd if expd > 0 else np.nan,
                   expected_pooled_self_share=float(np.sum((own / n_pool)[dd]) / e_pool[keep_p].sum())
                   if e_pool[keep_p].sum() > 0 else np.nan,
                   stored=float(np.nansum(s[d >= min_diag])))
    else:
        keep = np.isfinite(m)
        tot, nv = trans_exp[frozenset((r.chrom1, r.chrom2))]
        mean = tot / nv if nv else np.nan
        obs = float(m[keep].sum())
        expd = float(mean * keep.sum())
        row.update(contact='trans', separation_bp=np.nan, n_pixels=int(keep.sum()), n_box=int(m.size),
                   n_masked=int((~keep).sum()), observed=obs, expected=expd,
                   oe=obs / expd if expd > 0 else np.nan, expected_pooled=np.nan, oe_pooled=np.nan,
                   expected_self_share=obs / tot if tot > 0 else np.nan, expected_pooled_self_share=np.nan,
                   stored=float(np.nansum(s)))
    row['per_million'] = row['stored'] / total * 1e6 if total else np.nan
    return row


def with_flank_strength(table):
    """Set flank_strength on the across_flanks rows of a pair table (in place) and return the flanks table (per
    interval A, B, C and flank_strength; empty without flanked intervals)."""
    flanks = pd.DataFrame()
    table['flank_strength'] = np.nan
    flanked_rows = table['class'].str.contains(':', regex=False)
    if flanked_rows.any():
        f = table[flanked_rows].assign(group=lambda t: t['class'].str.rsplit(':', n=1).str[0],
                                       role=lambda t: t['class'].str.rsplit(':', n=1).str[1])
        wide = f.pivot_table(index=['group', 'name', 'interval'], columns='role', values='observed', aggfunc='sum')
        need = ['across_flanks', 'left_flank', 'right_flank']
        if set(need) <= set(wide.columns):
            flanks = wide[need].rename(columns={'across_flanks': 'A_across_flanks', 'left_flank': 'B_left_flank',
                                                'right_flank': 'C_right_flank'}).reset_index()
            own = flanks.B_left_flank + flanks.C_right_flank   # none when the squares hold only ignored diagonals
            with np.errstate(invalid='ignore', divide='ignore'):
                flanks['flank_strength'] = (flanks.A_across_flanks / (own / 4)).where(own > 0)
            score = flanks.set_index(['group', 'name', 'interval']).flank_strength
            across = flanked_rows & table['class'].str.endswith(':across_flanks')
            idx = pd.MultiIndex.from_arrays([table.loc[across, 'class'].str.rsplit(':', n=1).str[0],
                                             table.loc[across, 'name'], table.loc[across, 'interval']])
            table.loc[across, 'flank_strength'] = score.reindex(idx).to_numpy()
    return flanks


def class_rows(table):
    """Per class and contact: oe of the summed observed over the summed expected (a pileup), the median pair O/E, the
    pooled reading, the expected-weighted self share, the summed per_million, the median flank strength."""
    classes = []
    for (cls, contact), g in table.groupby(['class', 'contact'], sort=False):
        expd = g.expected.sum()
        box = g.n_box.sum()
        classes.append({'class': cls, 'contact': contact, 'n_pairs': len(g), 'n_pixels': int(g.n_pixels.sum()),
                        'masked_share': float(g.n_masked.sum() / box) if box else np.nan,
                        'oe': g.observed.sum() / expd if expd > 0 else np.nan, 'oe_median': float(g.oe.median()),
                        'oe_pooled': g.observed.sum() / g.expected_pooled.sum() if g.expected_pooled.sum() > 0 else np.nan,
                        'expected_self_share': float((g.expected_self_share * g.expected).sum() / expd) if expd > 0 else np.nan,
                        'per_million': float(g.per_million.sum()),
                        'flank_strength_median': float(g.flank_strength.median()) if g.flank_strength.notna().any()
                        else np.nan})
    return pd.DataFrame(classes)


def why_empty(frame):
    """oe_why_empty and oe_pooled_why_empty of a pair or class table: the pooled expected is a cis distance
    expected; a box with no finite pixel (masked bins, or only diagonals under ignore_diags) has no O/E."""
    if len(frame):
        none = frame.n_pixels.eq(0)
        frame['oe_why_empty'] = np.where(none, 'no finite pixel in the box', '')
        frame['oe_pooled_why_empty'] = np.where(frame.contact.eq('trans'), 'trans: the pooled expected is a cis distance '
                                                'expected', np.where(none, 'no finite pixel in the box', ''))
        if 'flank_strength_median' in frame:
            across = frame['class'].astype(str).str.endswith(':across_flanks')
            frame['flank_strength_why_empty'] = np.where(
                across & frame.flank_strength_median.isna(), 'no interval of the class with contacts in its flank squares '
                '(B + C = 0) or in the across-flank box', '')
    return frame


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    if p['resolution'] is not None and int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the map has {clr.binsize} bp bins, resolution {p["resolution"]} was asked')
    chroms = select_chroms(clr, p['chroms'])
    weight = None if str(p['weight']).upper() == 'NONE' else str(p['weight'])
    notes = []
    if weight is not None and weight not in clr.bins().columns:
        if str(job.get('map_normalization', '')).upper() != 'NONE':
            raise ValueError(f'the map has no weight column {weight!r}; weight=NONE reads the stored values')
        notes.append(f'the map has no {weight!r} column and its registration says the stored values are already '
                     'normalized (map_normalization NONE): the stored values are read')
        weight = None
    min_diag = int(p['ignore_diags']) if p['ignore_diags'] is not None else (weight_ignore_diags(clr, weight) if weight else 2)
    pairs = build_pairs(job, p, clr, chroms, notes)
    res = int(clr.binsize)
    view = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms], 'name': chroms})
    nproc = int(job.get('nproc', 1))
    col_sum = 'balanced.sum' if weight else 'count.sum'
    # the cis and the trans expected each pass over every pixel: run them side by side, the job's cores split between
    # them (cooltools sums the same pixel chunks in the same order whatever nproc, so the values do not move)
    two = len(chroms) > 1
    with ThreadPoolExecutor(2 if two else 1) as pool:
        cis_job = pool.submit(cooltools.expected_cis, clr, view_df=view, clr_weight_name=weight, ignore_diags=min_diag,
                              smooth=False, aggregate_smoothed=False, nproc=max(1, nproc - nproc // 2) if two else nproc)
        trans_job = (pool.submit(cooltools.expected_trans, clr, view_df=view, clr_weight_name=weight,
                                 nproc=max(1, nproc // 2)) if two else None)
        exp, et = cis_job.result(), (trans_job.result() if two else None)
    exp = exp[exp.region1.eq(exp.region2)]
    per_chrom = {c: g.set_index('dist') for c, g in exp.groupby('region1')}
    pooled = exp.groupby('dist')[[col_sum, 'n_valid']].sum()
    pooled_avg = (pooled[col_sum] / pooled['n_valid'].replace(0, np.nan)).to_dict()
    trans_exp = {}
    if two:
        et = et.rename(columns={col_sum: 'sum_', 'n_valid': 'n_'})
        for r in et.itertuples(index=False):
            trans_exp[frozenset((r.region1, r.region2))] = (float(r.sum_), float(r.n_))
    # whole-map scaling: stored values with both bins on the chosen chromosomes
    bins = clr.bins()[['chrom']][:]
    ok_bin = bins.chrom.astype(str).isin(chroms).to_numpy()
    total, n = 0.0, int(clr.info['nnz'])
    for lo in range(0, n, 20_000_000):
        px = clr.pixels()[lo:min(n, lo + 20_000_000)]
        total += float(px['count'][ok_bin[px.bin1_id.to_numpy()] & ok_bin[px.bin2_id.to_numpy()]].sum())
    bal = clr.matrix(balance=weight if weight else False)
    raw = clr.matrix(balance=False)
    box = lambda r: measure_box(r, clr, bal, raw, min_diag, col_sum, per_chrom, pooled, pooled_avg, trans_exp, total)
    table = pd.DataFrame([box(r) for r in pairs.itertuples(index=False)])

    flanks = with_flank_strength(table)
    classes = class_rows(table)
    # cells empty by definition say why, so a reading empty there is not read as none found: the pooled expected
    # is a cis distance expected; a box with no finite pixel (masked bins, or only diagonals under ignore_diags) has no O/E
    for frame in (table, classes):
        why_empty(frame)
    # with a mask (common_mask over the maps of a comparison): every box again with the mask's bins left out too, the
    # expected still this map's own; both written, the own pixels the main reading (which set a change rests on
    # depends on the maps, so neither is fixed for a comparison)
    by_mask, basis_mask = pd.DataFrame(), ''
    if job['inputs'].get('mask'):
        bad = read_mask(job['inputs']['mask'], clr)
        masked_bal = Masked(bal, clr, bad)
        common = pd.DataFrame([measure_box(r, clr, masked_bal, raw, min_diag, col_sum, per_chrom, pooled, pooled_avg,
                                           trans_exp, total) for r in pairs.itertuples(index=False)])
        with_flank_strength(common)
        common = why_empty(class_rows(common))
        classes = classes.merge(common[['class', 'contact', 'oe', 'masked_share']].rename(
            columns={'oe': 'oe_common_mask', 'masked_share': 'masked_share_common_mask'}), on=['class', 'contact'], how='left')
        by_mask = pd.concat([classes.drop(columns=['oe_common_mask', 'masked_share_common_mask']).assign(mask='each'),
                             common.assign(mask='common')], ignore_index=True)
        by_mask = by_mask[['mask'] + [c for c in by_mask.columns if c != 'mask']]
        basis_mask = mask_basis(classes, common, int(bad.sum()))
    # the end classes at half and double ends_bp too (readings.across over ends_bp): which pixels count as the ends
    # is a choice the data does not settle, so the same class reading is computed at each width
    by_width = pd.DataFrame()
    if p['ends_bp']:
        res_bp = int(clr.binsize)
        parts = []
        for e in end_widths(int(p['ends_bp']), res_bp):
            ends = end_pairs(e, chroms, clr.chromsizes, [])
            if ends:
                ends = on_chroms(pd.DataFrame(ends), list(clr.chromnames), chroms, [])
                boxes = pd.DataFrame([box(r) for r in ends.itertuples(index=False)]).assign(flank_strength=np.nan)
                parts.append(class_rows(boxes).assign(ends_bp=e))
        if parts:
            by_width = why_empty(pd.concat(parts, ignore_index=True))
    # the end windows between chromosomes by end combination (readings.across at all): a reference may read one side
    # only, a choice the data do not settle, and the combinations can move different ways between maps
    by_side = ends_by_side(table)
    # the flanked classes at half and double flank_bp too (readings.across over flank_bp): flanks on the scale of the
    # block read across it, wider ones reach into the neighbouring chromatin, a choice the data do not settle
    flanks_by_width = pd.DataFrame()
    flanked = job['inputs'].get('flanked') or {}
    basis_flanks = ''
    if flanked and p['flank_bp']:
        w, parts = int(p['flank_bp']), []
        for e in end_widths(w, res):
            if e == w:      # the call's own width: the main classes' rows, identical to the main reading
                parts.append(classes[classes['class'].str.contains(':', regex=False)].assign(flank_bp=e))
                continue
            rows = flank_pairs(flanked, e, list(clr.chromnames), chroms, clr.chromsizes)
            if rows:
                at = on_chroms(pd.DataFrame(rows), list(clr.chromnames), chroms, [])
                boxes = pd.DataFrame([box(r) for r in at.itertuples(index=False)])
                with_flank_strength(boxes)
                parts.append(why_empty(class_rows(boxes)).assign(flank_bp=e))
        flanks_by_width = pd.concat(parts, ignore_index=True)
        basis_flanks = flank_basis(table, end_widths(w, res), w)
    tables = {}
    for name, frame in ([('classes', classes), ('pairs', table)] + ([('flanks', flanks)] if len(flanks) else [])
                        + ([('ends_by_width', by_width)] if len(by_width) else [])
                        + ([('ends_by_side', by_side)] if len(by_side) else [])
                        + ([('flanks_by_width', flanks_by_width)] if len(flanks_by_width) else [])
                        + ([('by_mask', by_mask)] if len(by_mask) else [])):
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.10g')
        tables[name] = path
    facts = dict(bin_size=res, chroms=chroms, weight=weight or 'NONE', min_diag=min_diag, n_pairs=len(table),
                 on_these_data=[t for t in (basis_mask or masked_basis(classes), self_share_basis(classes), basis_flanks)
                                if t],
                 total_stored=total, seconds=timer.seconds(),
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chromosomes, unsmoothed) / expected_trans, '
                      'cooler matrix fetch')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

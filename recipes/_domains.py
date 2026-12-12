"""Domain family helpers (domain_strength, domain_rescaled_pileup, arrowhead_domains). Plain numpy/pandas/cooler/cooltools
in the registered image; no engine import.

Functions:
- `read_domains`, `domains_in_view`  the domains of a measure: given intervals inside one view region, or the intervals
                         between adjacent boundary starts within a view region, the two ends excluded (the rules
                         domain_strength uses)
- `incident_sums`        Krijger 2016 domain score, each domain on its own bins
- `CisPixels`, `diagonal_expected`, `block_oe`, `chrom_blocks`  one read of a chromosome's pixels for the domain
                         measures: the cis expected (equal to cooltools expected_cis) and the O/E sums and pixel counts
                         of domain blocks (equal to the dense region matrix's)
- `matched_sums`, `matched`  contacts inside domains and between neighbouring domains at each distance (O/E sums and
                         pixel pair counts), and the two read at matched distance over a band of distances;
                         `distance_bands`, `weight`, `weight_median_bp` the bands read and where the weight lies
- `selection`            the maps a domain set was selected on, against the map a job reads (_selection)
- `rescaled_block`       the domain block of a coolpup.py rescaled pileup
- `corner_pairs`         Rao 2014 / Rao 2017 corner rule

A domains input is an interval table (chrom start end ...; reference_boundaries' domains, arrowhead_domains' domains,
any TAD list) or a boundary table (reference_boundaries' boundaries with `evaluable`, an insulation_track table with
`is_boundary`): then the domains lie between adjacent boundary starts within one view region. A selected_on column
(_selection: reference_boundaries writes it) travels with the domains; a domain made from two boundaries carries both."""
import numpy as np
import pandas as pd

from _boundary import domains_between
from _selection import UNKNOWN, join, said, selection_read, unknown_choice

COORDS = ['chrom', 'start', 'end']


def read_domains(path, chroms):
    """(table, kind, source): kind 'boundaries' (rows are boundary bins) or 'intervals' (rows are domains), on the
    selected chromosomes, chromosome names as the table spells them."""
    table = pd.read_csv(path, sep='\t', dtype={'chrom': str}, comment=None)
    if 'chrom' not in table.columns:
        # a header-less BED: chrom start end ...
        table = pd.read_csv(path, sep='\t', header=None, dtype={0: str}, comment='#')
        table = table.rename(columns={0: 'chrom', 1: 'start', 2: 'end'})
    for col in ('start', 'end') if 'end' in table.columns else ('start',):
        table[col] = pd.to_numeric(table[col]).astype('int64')
    if 'is_boundary' in table.columns:
        table = table[table.is_boundary.astype(str).str.lower().isin(['true', '1'])]
        kind, source = 'boundaries', 'between adjacent boundaries of an insulation track'
    elif 'evaluable' in table.columns and 'strength' in table.columns:
        kind, source = 'boundaries', 'between adjacent boundaries of a boundary table'
    else:
        kind, source = 'intervals', 'the given intervals'
    return table, kind, source


def spell(table, clr_names):
    """The table with its chromosomes spelled as the map spells them ('1' ~ 'chr1'); rows elsewhere dropped."""
    from _hic import name_map
    mapping = name_map(table.chrom.astype(str).unique(), clr_names, join=('intervals', 'map'))
    out = table.assign(chrom=table.chrom.astype(str).map(mapping))
    return out.dropna(subset=['chrom']).reset_index(drop=True), {k: v for k, v in mapping.items() if k != v}


def domains_in_view(table, kind, view):
    """(domains with a `region` column, n given intervals left out because they cross a region end). Boundary tables:
    adjacent starts within each region; intervals: those whose start lies in a region and whose end does not pass it
    (domains lie within one expected view region)."""
    parts, dropped = [], 0
    for region in view.itertuples():
        inside = table[(table.chrom == region.chrom) & (table.start >= region.start) & (table.start < region.end)]
        if kind == 'boundaries':
            d = domains_between(inside)
        else:
            d = inside[COORDS + [c for c in ('selected_on',) if c in inside]].copy()
            keep = d.end <= region.end
            dropped += int((~keep).sum())
            d = d[keep]
        parts.append(d.assign(region=region.name))
    if not parts:
        return pd.DataFrame(columns=COORDS + ['selected_on', 'region']), dropped
    dom = pd.concat(parts, ignore_index=True).sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True)
    return dom, dropped


def prepare(job):
    """The shared first steps of a per-sample domain measure: (clr, chroms, domains with region, view, facts, notes).
    Params read: resolution, chroms, view, weight."""
    import cooler
    from _hic import arms_view, joined_chroms_of, select_chroms
    p = job['params']
    clr = cooler.Cooler(job['inputs']['map'])
    if int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the map has {clr.binsize} bp bins, not resolution={p["resolution"]}')
    # the map is read on the chromosomes the domains' call read too (joined_inputs): a chromosome that call did not read
    # has no domains because nobody looked, not because it has none; facts joined_chroms names it
    chroms, joined = joined_chroms_of(job, select_chroms(clr, p['chroms']))
    table, kind, source = read_domains(job['inputs']['domains'], chroms)
    src = (job.get('sources') or {}).get('domains') or {}
    if p.get('selected_on') not in (None, 'auto'):
        # the caller's value holds for every domain ('none': chosen on no map read here)
        table['selected_on'], how = join(p['selected_on']), 'given (selected_on=)'
    elif 'selected_on' in table:
        how = 'the domains table\'s selected_on column'
    elif 'is_boundary' in table and src.get('measure') == 'insulation_track' and src.get('label'):
        # one sample's insulation track: its own calls chose the domains
        table['selected_on'], how = src['label'], f'the calls of {src["label"]}\'s own insulation track'
    else:
        table['selected_on'], how = UNKNOWN, 'not known: the domains table has no selected_on column'
    table, renamed = spell(table, clr.chromnames)
    table = table[table.chrom.isin(chroms)]
    used = [c for c in chroms if (table.chrom == c).any()]
    if not used:
        raise ValueError(f'no domain or boundary lies on the selected chromosomes {chroms[:10]}; the table has '
                         f'{sorted(table.chrom.unique())[:10]}')
    arms = (job.get('references') or {}).get('arms')
    view = arms_view(clr, arms, used, p.get('view', 'arms'))
    dom, dropped = domains_in_view(table, kind, view)
    # view=arms reads a chromosome with no arm table entry (a contig name the table lacks, such as a phased
    # homolog's chrXmat) whole: the fact names those chromosomes, since a domain over their centromere is read there
    whole = [c for c in used if ((view.chrom == c) & (view.start == 0) & (view.end == int(clr.chromsizes[c]))).any()]
    view_kind = ('chrom' if p.get('view') == 'chrom' or arms is None else
                 'arms' if not whole else f'arms; whole chromosome for {", ".join(whole)} (no arm table entry)')
    facts = {'bin_size': int(clr.binsize), 'chroms': used, 'domains_source': source, 'domains_kind': kind,
             'view': view_kind, 'n_regions': int(len(view)), 'n_dropped_crossing': dropped,
             'chromosome_names': renamed or 'as given', 'weight': p['weight'], 'selected_on_from': how, **joined}
    notes = []
    if dropped:
        notes.append(f'{dropped} given domains cross a view region boundary (a centromere with view arms) and are left '
                     'out; view=chrom reads them on whole chromosomes')
    return clr, used, dom, view, facts, notes


def chroms_left_out(facts):
    """A summary row's chroms_left_out: the chromosomes of chroms left out because the domains' call did not read them,
    and its chroms (facts joined_chroms); '' when none is."""
    said = facts.get('joined_chroms', '')
    return said.split(': ', 1)[1] if said else ''


def bin_span(start, end, size, offset=0):
    """Bins [lo, hi) of an interval: floor(start / size) to ceil(end / size), minus offset."""
    return start // size - offset, -(-end // size) - offset


class CisPixels:
    """One chromosome's stored upper-triangle pixels read once (cooler's sparse fetch: the balanced value as cooler's
    matrix gives it, divisive weights inverted; no pandas join), and its bins' weights. Serves the cis expected, the
    O/E blocks and the domain score of the domain measures from the one read (each read the chromosome again before,
    and the expected was cooltools' own pass over the pixels)."""

    def __init__(self, clr, chrom, weight):
        self.offset = int(clr.offset(chrom))
        self.n = int(clr.extent(chrom)[1]) - self.offset
        w = clr.bins().fetch(chrom)[weight].to_numpy(dtype=float) if weight else np.ones(self.n)
        self.good = np.isfinite(w)
        m = clr.matrix(balance=weight or False, sparse=True).fetch(chrom).tocoo()
        keep = m.col >= m.row
        self.i, self.j, self.v = m.row[keep].astype(np.int64), m.col[keep].astype(np.int64), m.data[keep].astype(float)

    def region(self, lo, hi):
        """(i, j, value, good) of the pixels with both bins in [lo, hi) (chromosome bins), counted from lo."""
        keep = (self.i >= lo) & (self.j < hi)
        return self.i[keep] - lo, self.j[keep] - lo, self.v[keep], self.good[lo:hi]


def diagonal_expected(i, j, v, good, ignore_diags, own=None):
    """cooltools 0.7.0 expected_cis (smooth off) of one view region, `balanced.avg` per diagonal d = 0 .. n - 1: the sum
    of the balanced values on the diagonal (NaN skipped) over n_valid, the positions whose two bins both have a weight
    (cooltools: n_total minus count_bad_pixels_per_diag); NaN below ignore_diags. `own`: the region's bins whose pixels
    enter the sum; cooltools gives a bin that straddles two view regions to the later one (assign_supports) while
    counting it in both regions' n_valid. tests/references/check_domain_block_oe.py held it equal to
    cooltools.expected_cis (the rows domain_block_oe/* of tests/cases.yaml keep those outputs)."""
    n = len(good)
    d = j - i
    finite = np.isfinite(v) if own is None else np.isfinite(v) & own[i] & own[j]
    total = np.bincount(d[finite], weights=v[finite], minlength=n)[:n]
    g = good.astype(np.int64)
    n_valid = np.convolve(g[::-1], g)[n - 1:]                   # good pairs at offset 0 .. n - 1
    with np.errstate(invalid='ignore', divide='ignore'):
        avg = total / n_valid
    avg[:int(ignore_diags)] = np.nan
    return avg


def block_oe(i, j, v, good, min_diag, expected, blocks):
    """Per block ((row_lo, row_hi), (col_lo, col_hi)) in bins of one view region (pixels counted from its first bin, as
    CisPixels.region gives them): (sum, n) of the finite O/E values of its pixels (i, j) with j - i >= min_diag, the
    map's zeros counted, exactly as the dense region matrix divided by `expected` at the pixel's diagonal reads them;
    no dense matrix is made. A position counts when both bins have a finite weight and the expected at its diagonal is
    finite and not 0 (a stored pixel there gives a finite O/E, an unstored one 0); the sum adds the stored pixels' O/E."""
    import scipy.sparse as sp
    n = len(good)
    e = np.asarray(expected, dtype=float)[:n]
    ok = np.isfinite(e) & (e != 0)
    d = j - i
    keep = (d >= min_diag) & (d >= 0) & np.isfinite(v)
    i, j, d, v = i[keep], j[keep], d[keep], v[keep]
    keep = ok[d]
    oe = sp.csr_matrix((v[keep] / e[d[keep]], (i[keep], j[keep])), shape=(n, n))
    usable = np.r_[ok, False]
    out = []
    for (r0, r1), (c0, c1) in blocks:
        r0, r1, c0, c1 = max(r0, 0), min(r1, n), max(c0, 0), min(c1, n)
        if r1 <= r0 or c1 <= c0:
            out.append((0.0, 0))
            continue
        # pairs of good bins at each offset j - i: offsets c0 - r1 + 1 .. c1 - 1 - r0
        pairs = np.convolve(good[r0:r1][::-1].astype(np.int64), good[c0:c1].astype(np.int64))
        offset = np.arange(len(pairs)) + (c0 - r1 + 1)
        take = (offset >= min_diag) & (offset >= 0)
        count = int(pairs[take][usable[np.minimum(offset[take], n)]].sum())
        out.append((float(oe[r0:r1, c0:c1].sum()), count))
    return out


def chrom_blocks(clr, chroms, view, weight, ignore_diags, blocks_of, also=None):
    """Per chromosome of `chroms` with a view region: (chrom, CisPixels, {region name: [(sum, n), ...]}, {region name:
    also's value}), the chromosome read once, each region's expected from its pixels (diagonal_expected) and its
    blocks' O/E sums (block_oe). blocks_of(region row, first bin of the region on its chromosome) gives the region's
    blocks in region bins (none: the region is skipped); also(region row, first bin, i, j, v, good, expected), when
    given, reads the same region's pixels once more. One chromosome's pixels are held at a time."""
    size = int(clr.binsize)
    for chrom in chroms:
        regions = view[view.chrom == chrom]
        if not len(regions):
            continue
        px = CisPixels(clr, chrom, weight)
        owner = np.full(px.n, -1)                       # the last view region over each bin (cooltools assign_supports)
        for k, region in enumerate(regions.itertuples()):
            owner[region.start // size:min(-(-region.end // size), px.n)] = k
        sums, extra = {}, {}
        for k, region in enumerate(regions.itertuples()):
            lo, hi = region.start // size, min(-(-region.end // size), px.n)
            blocks = blocks_of(region, lo)
            if not blocks:
                continue
            i, j, v, good = px.region(lo, hi)
            e = diagonal_expected(i, j, v, good, ignore_diags, owner[lo:hi] == k)
            sums[region.name] = block_oe(i, j, v, good, ignore_diags, e, blocks)
            if also is not None:
                extra[region.name] = also(region, lo, i, j, v, good, e)
        yield chrom, px, sums, extra


NESTED = 'the domains overlap or nest, so the next domain is not defined'
SHARED_BIN = ('two neighbouring domains meet inside one bin at this resolution, so that bin would be inside both and '
              'between them')


def nested(dom):
    """True when two domains of one region overlap (Arrowhead domains nest; a tiling does not)."""
    for _, g in dom.groupby('region', sort=False):
        g = g.sort_values(['start', 'end'])
        if (g.start.to_numpy()[1:] < g.end.to_numpy()[:-1]).any():
            return True
    return False


def overlapping(dom, size):
    """Why inside against between is not defined on these domains at `size` bp bins, or '': two domains of one region
    overlap (NESTED), or two that do not overlap in bp share a bin once each is widened to whole bins (bin_span:
    SHARED_BIN). The per-domain readings stay defined: each reads its own bins."""
    if nested(dom):
        return NESTED
    for _, g in dom.groupby('region', sort=False):
        g = g.sort_values(['start', 'end'])
        lo, hi = g.start.to_numpy() // size, -(-g.end.to_numpy() // size)
        if (lo[1:] < hi[:-1]).any():
            return SHARED_BIN
    return ''


# ---------------------------------------------------------------------------------------- inside against between

def matched_sums(i, j, v, good, expected, spans, min_diag):
    """Per distance d (bins) in one view region: (Ws, Wn, Bs, Bn), the O/E sums and the pixel pair counts inside a
    domain (both bins in one domain) and between neighbours (one bin in a domain, the other in the next domain in
    start order; a gap between them is allowed). spans: the region's domains as bin spans [lo, hi), in start order and
    not overlapping. A pair counts as block_oe counts it: both bins with a finite weight, d >= min_diag, the expected
    at d finite and not 0, the map's zeros counted (a stored pixel adds its O/E)."""
    n = len(good)
    spans = [(max(a, 0), min(b, n)) for a, b in spans]
    spans = [(a, b) for a, b in spans if b > a]
    if not spans:
        return (np.zeros(0),) * 4
    lo = np.array([a for a, _ in spans])
    hi = np.array([b for _, b in spans])
    top = max(int((hi - lo).max()) - 1, int((hi[1:] - 1 - lo[:-1]).max()) if len(spans) > 1 else 0)
    e = np.asarray(expected, dtype=float)[:n]
    ok = np.zeros(top + 1, bool)
    ok[:min(top + 1, n)] = np.isfinite(e[:top + 1]) & (e[:top + 1] != 0)
    ok[:min_diag] = False
    dom = np.full(n, -1)
    for k, (a, b) in enumerate(spans):
        dom[a:b] = k
    d = j - i
    keep = (d >= 0) & (d <= top) & np.isfinite(v)
    i, j, d, v = i[keep], j[keep], d[keep], v[keep]
    keep = ok[d]
    i, j, d, oe = i[keep], j[keep], d[keep], v[keep] / e[d[keep]]
    di, dj = dom[i], dom[j]
    inside = (di >= 0) & (di == dj)
    between = (di >= 0) & (dj == di + 1)
    Ws = np.bincount(d[inside], weights=oe[inside], minlength=top + 1)
    Bs = np.bincount(d[between], weights=oe[between], minlength=top + 1)
    Wn, Bn = np.zeros(top + 1), np.zeros(top + 1)
    g = good.astype(np.int64)
    for k in np.flatnonzero(ok):
        P = np.r_[0, np.cumsum(g[:n - k] * g[k:])]           # pairs of good bins (x, x + k) with x < upto
        def pairs(a, b):                                     # first bins x in [a, b)
            a, b = np.clip(a, 0, n - k), np.clip(b, 0, n - k)
            return float(np.where(b > a, P[b] - P[a], 0).sum())
        Wn[k] = pairs(lo, hi - k)
        Bn[k] = pairs(np.maximum(lo[:-1], lo[1:] - k), np.minimum(hi[:-1], hi[1:] - k))
    return Ws, Wn, Bs, Bn


def add_sums(total, part):
    """Per-distance sums added, the shorter padded with zeros."""
    if total is None:
        return [np.asarray(x, dtype=float) for x in part]
    out = []
    for a, b in zip(total, part):
        m = max(len(a), len(b))
        out.append(np.pad(a, (0, m - len(a))) + np.pad(b, (0, m - len(b))))
    return out


# bands of distance the two halves are read in (bp, [low, high)): fixed below 2 Mb, then doubling (2-4 Mb, 4-8 Mb, ...)
# up to the band holding the longest distance with pixel pairs of both kinds (distance_bands); the row `all` reads
# every distance
SHORT_BANDS = (('0-200kb', 0, 200_000), ('200-500kb', 200_000, 500_000), ('500kb-1Mb', 500_000, 1_000_000),
               ('1-2Mb', 1_000_000, 2_000_000))
ALL = 'all'


def distance_bands(sums, size):
    """The bands of distance of these sums: SHORT_BANDS, then [2^k, 2^(k+1)) Mb from 2 Mb while the band's low end
    is at or below the longest distance with pixel pairs of both kinds, inside and between (none past it: a band
    with no distance holding both kinds has no reading and is not written). Domains far longer than 2 Mb (a chromosome cut in two at one position) put most of
    the main reading's weight in these bands; without them one open band would hide where in distance it lies."""
    out = list(SHORT_BANDS)
    if sums is None or not len(sums[1]):
        return out
    has = np.flatnonzero((np.asarray(sums[1]) > 0) & (np.asarray(sums[3]) > 0))
    longest = int(has[-1]) * size if has.size else -1
    low = 2_000_000
    while low <= longest:
        out.append((f'{low // 1_000_000}-{2 * low // 1_000_000}Mb', low, 2 * low))
        low *= 2
    return out


def weight(sums, size, low=0, high=np.inf):
    """The main reading's weight over the distances in [low, high) bp: the sum of the smaller of the two pixel pair
    counts (inside, between) at each distance, as matched weighs them."""
    _, Wn, _, Bn = sums
    dist = np.arange(len(Wn)) * size
    return float(np.minimum(Wn, Bn)[(dist >= low) & (dist < high)].sum())


def weight_median_bp(sums, size):
    """The distance (bp) at or beyond which half of the main reading's weight lies (NaN with no weight)."""
    _, Wn, _, Bn = sums
    w = np.minimum(Wn, Bn)
    if not w.sum():
        return np.nan
    tail = np.cumsum(w[::-1])[::-1]                       # weight at this distance and beyond
    return float(np.flatnonzero(tail >= w.sum() / 2)[-1] * size)


def matched(sums, size, low=0, high=np.inf):
    """(inside over between, inside, between, pixel pairs inside, pixel pairs between) at matched distance over the
    distances in [low, high) bp: at each distance the mean O/E inside and between, each weighted by the smaller of
    the two pixel pair counts (a distance with no pair of one kind weighs nothing); NaN where no distance has both."""
    Ws, Wn, Bs, Bn = sums
    dist = np.arange(len(Wn)) * size
    sel = (dist >= low) & (dist < high)
    w = np.where(sel, np.minimum(Wn, Bn), 0)
    if not w.sum():
        return np.nan, np.nan, np.nan, int(Wn[sel].sum()), int(Bn[sel].sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        W = np.where(Wn > 0, Ws / np.where(Wn > 0, Wn, 1), 0)
        B = np.where(Bn > 0, Bs / np.where(Bn > 0, Bn, 1), 0)
    inside, between = (w * W).sum() / w.sum(), (w * B).sum() / w.sum()
    return (inside / between if between else np.nan), inside, between, int(Wn[sel].sum()), int(Bn[sel].sum())


# ----------------------------------------------------------------------------------------------------- selection

def selection(dom, label):
    """(the selection count columns of the map `label` over the domains (_selection: high, low, either way, unknown),
    facts): which of the domains were selected on the map this job reads. Whether the maps a comparison reads were
    selected alike is judged where every map is seen (object_change over the per-domain tables)."""
    marks = dict(enumerate(dom.selected_on)) if 'selected_on' in dom else {k: UNKNOWN for k in range(len(dom))}
    row = selection_read(marks, [label])[label]
    row.pop('selected_on_read_mixed', None)
    n, unknown = len(marks), row['n_selected_unknown']
    # not known (no selected_on) is not the same as known and not selected here ('none of N')
    text = (f'not known for any of {n:,} domains' if n and unknown == n else
            said(row, n, 'domains') + (f'; not known for {unknown:,}' if unknown else ''))
    facts = {'selected_on_read': text}
    if unknown:
        facts['choices'] = {'selected_on': unknown_choice(unknown, n, 'domains')}
    return row, facts


# ------------------------------------------------------------------------------------------------- domain score

def incident_sums(clr, chrom, spans, weight, min_diag, pixels=None):
    """Per domain (bin spans [lo, hi) on one chromosome): (inside, touching, n_valid) of the balanced cis pixels of the
    whole chromosome, upper triangle with j - i >= min_diag, finite values, each pixel once. inside = pixels with both
    bins in the domain; touching = pixels with at least one bin in it (row sums + column sums - inside). Each domain
    is read on its own bins, so nested domains are scored correctly. `pixels`: the chromosome's CisPixels when the
    caller has read them already."""
    import scipy.sparse as sp
    px = pixels if pixels is not None else CisPixels(clr, chrom, weight)
    n = px.n
    keep = (px.j - px.i >= min_diag) & np.isfinite(px.v)
    i, j, v = px.i[keep], px.j[keep], px.v[keep]
    m = sp.csr_matrix((v, (i, j)), shape=(n, n))
    ones = sp.csr_matrix((np.ones_like(v), (i, j)), shape=(n, n))
    rows = np.asarray(m.sum(axis=1)).ravel()
    cols = np.asarray(m.sum(axis=0)).ravel()
    rc = np.r_[0.0, np.cumsum(rows)]
    cc = np.r_[0.0, np.cumsum(cols)]
    out = []
    for lo, hi in spans:
        inside = float(m[lo:hi, lo:hi].sum())
        out.append((inside, float(rc[hi] - rc[lo] + cc[hi] - cc[lo] - inside), int(ones[lo:hi, lo:hi].nnz)))
    return out


# ------------------------------------------------------------------------------------------------ rescaled pileup

def rescaled_block(size, flank):
    """Start and stop of the domain block in a rescaled matrix of `size` bins: the window is the domain plus `flank`
    domain sizes on each side."""
    unit = size / (1 + 2 * flank)
    return int(round(flank * unit)), int(round((flank + 1) * unit))


def rescaled_readouts(matrix, flank):
    """domain_oe: mean of the domain block; flank_oe: mean of the two blocks between the domain and its flanks in the
    upper triangle (upstream flank x domain, domain x downstream flank; the pileup is symmetric); NaN pixels left out."""
    n = matrix.shape[0]
    lo, hi = rescaled_block(n, flank)
    between = np.concatenate([matrix[:lo, lo:hi].ravel(), matrix[lo:hi, hi:].ravel()])
    with np.errstate(invalid='ignore'):
        inside = matrix[lo:hi, lo:hi]
        domain_oe = float(np.nanmean(inside)) if np.isfinite(inside).any() else np.nan
        flank_oe = float(np.nanmean(between)) if np.isfinite(between).any() else np.nan
        return {'domain_oe': domain_oe, 'flank_oe': flank_oe,
                'domain_over_flank': domain_oe / flank_oe if np.isfinite(flank_oe) and flank_oe != 0 else np.nan,
                'block': [lo, hi]}


# ------------------------------------------------------------------------------------------------- loop domains

def gap(point, start, end):
    """Distance from a coordinate to an interval (0 inside it)."""
    return np.maximum(0, np.maximum(start - point, point - end))


def corner_pairs(domains, loops, max_offset, length_fraction):
    """Pairs (domain index, loop index, offset_start, offset_end, tolerance) of a domain and a loop whose anchors lie
    within min(max_offset, length_fraction x domain length) of the domain's start and end (Rao 2014 / Rao 2017 STAR
    Methods); the distance is from the corner coordinate to the anchor bin (0 inside it), as the reference
    run reads it. Cis loops on the domain's chromosome only."""
    pairs = []
    for chrom, d in domains.groupby('chrom', sort=False):
        l = loops[(loops.chrom1 == chrom) & (loops.chrom2 == chrom)]
        if not len(l):
            continue
        s1, e1 = l.start1.to_numpy(), l.end1.to_numpy()
        s2, e2 = l.start2.to_numpy(), l.end2.to_numpy()
        for di, ds, de in zip(d.index, d.start.to_numpy(), d.end.to_numpy()):
            tol = min(float(max_offset), float(length_fraction) * (de - ds))
            o1, o2 = gap(ds, s1, e1), gap(de, s2, e2)
            for li in np.flatnonzero((o1 <= tol) & (o2 <= tol)):
                pairs.append((di, l.index[li], int(o1[li]), int(o2[li]), tol))
    return pd.DataFrame(pairs, columns=['domain', 'loop', 'offset_start', 'offset_end', 'tolerance'])

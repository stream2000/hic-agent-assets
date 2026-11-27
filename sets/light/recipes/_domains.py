"""Domain family helpers (domain_strength, domain_score, adjacent_domain_contacts, domain_rescaled_pileup,
arrowhead_domains). Plain numpy/pandas/cooler/cooltools in the registered image; no engine import.

Carried over from the old core operators at tag compile-final-20261126 with the engine dependencies removed:
- `read_domains`, `domains_in_view`  measure_features.fixed_domains / measure_domains (the domains of a measure: given
                         intervals inside one view region, or the intervals between adjacent boundary starts within a
                         view region, the two ends excluded); the same rules domain_strength used
- `incident_sums`        measure_domains.score_readout (Krijger 2016 domain score), each domain on its own bins
- `rescaled_block`       domain_pileup.block (the domain block of a coolpup.py rescaled pileup)
- `corner_pairs`         loop_domains (Rao 2014 / Rao 2017 corner rule; references/loop_domains/corner_rule.py)

A domains input is an interval table (chrom start end ...; reference_boundaries' domains, arrowhead_domains' domains,
any TAD list) or a boundary table (reference_boundaries' boundaries with `evaluable`, an insulation_track table with
`is_boundary`): then the domains lie between adjacent boundary starts within one view region."""
import numpy as np
import pandas as pd

from _boundary import domains_between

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
    mapping = name_map(table.chrom.astype(str).unique(), clr_names)
    out = table.assign(chrom=table.chrom.astype(str).map(mapping))
    return out.dropna(subset=['chrom']).reset_index(drop=True), {k: v for k, v in mapping.items() if k != v}


def domains_in_view(table, kind, view):
    """(domains with a `region` column, n given intervals left out because they cross a region end). Boundary tables:
    adjacent starts within each region; intervals: those whose start lies in a region and whose end does not pass it
    (old measure_domains: domains lie within one expected view region)."""
    parts, dropped = [], 0
    for region in view.itertuples():
        inside = table[(table.chrom == region.chrom) & (table.start >= region.start) & (table.start < region.end)]
        if kind == 'boundaries':
            d = domains_between(inside)
        else:
            d = inside[COORDS].copy()
            keep = d.end <= region.end
            dropped += int((~keep).sum())
            d = d[keep]
        parts.append(d.assign(region=region.name))
    if not parts:
        return pd.DataFrame(columns=COORDS + ['region']), dropped
    dom = pd.concat(parts, ignore_index=True).sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True)
    return dom, dropped


def prepare(job):
    """The shared first steps of a per-sample domain measure: (clr, chroms, domains with region, view, facts, notes).
    Params read: resolution, chroms, view, weight."""
    import cooler
    from _hic import arms_view, select_chroms
    p = job['params']
    clr = cooler.Cooler(job['inputs']['map'])
    if int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the map has {clr.binsize} bp bins, not resolution={p["resolution"]}')
    chroms = select_chroms(clr, p['chroms'])
    table, kind, source = read_domains(job['inputs']['domains'], chroms)
    table, renamed = spell(table, clr.chromnames)
    table = table[table.chrom.isin(chroms)]
    used = [c for c in chroms if (table.chrom == c).any()]
    if not used:
        raise ValueError(f'no domain or boundary lies on the selected chromosomes {chroms[:10]}; the table has '
                         f'{sorted(table.chrom.unique())[:10]}')
    arms = (job.get('references') or {}).get('arms')
    view = arms_view(clr, arms, used, p.get('view', 'arms'))
    dom, dropped = domains_in_view(table, kind, view)
    view_kind = 'chrom' if (p.get('view') == 'chrom' or arms is None) else 'arms'
    facts = {'bin_size': int(clr.binsize), 'chroms': used, 'domains_source': source, 'domains_kind': kind,
             'view': view_kind, 'n_regions': int(len(view)), 'n_dropped_crossing': dropped,
             'chromosome_names': renamed or 'as given', 'weight': p['weight']}
    notes = []
    if dropped:
        notes.append(f'{dropped} given domains cross a view region boundary (a centromere with view arms) and are left out')
    return clr, used, dom, view, facts, notes


def bin_span(start, end, size, offset=0):
    """Bins [lo, hi) of an interval: floor(start / size) to ceil(end / size), minus offset."""
    return start // size - offset, -(-end // size) - offset


def expected_curve(exp, region_name, n):
    return exp.loc[exp.region1 == region_name].set_index('dist')['balanced.avg'].reindex(range(n)).to_numpy()


def nested(dom):
    """True when two domains of one region overlap (Arrowhead domains nest; a tiling does not)."""
    for _, g in dom.groupby('region', sort=False):
        g = g.sort_values(['start', 'end'])
        if (g.start.to_numpy()[1:] < g.end.to_numpy()[:-1]).any():
            return True
    return False


# ------------------------------------------------------------------------------------------------- domain score

def incident_sums(clr, chrom, spans, weight, min_diag):
    """Per domain (bin spans [lo, hi) on one chromosome): (inside, touching, n_valid) of the balanced cis pixels of the
    whole chromosome, upper triangle with j - i >= min_diag, finite values, each pixel once. inside = pixels with both
    bins in the domain; touching = pixels with at least one bin in it (row sums + column sums - inside). Each domain
    is read on its own bins, so nested domains are scored correctly."""
    import scipy.sparse as sp
    offset = clr.offset(chrom)
    n = clr.extent(chrom)[1] - offset
    px = clr.matrix(balance=weight, as_pixels=True).fetch(chrom)
    i = px.bin1_id.to_numpy() - offset
    j = px.bin2_id.to_numpy() - offset
    v = px.balanced.to_numpy(dtype=float)
    keep = (j - i >= min_diag) & np.isfinite(v)
    i, j, v = i[keep], j[keep], v[keep]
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
    domain sizes on each side (old domain_pileup.block, unchanged)."""
    unit = size / (1 + 2 * flank)
    return int(round(flank * unit)), int(round((flank + 1) * unit))


def rescaled_readouts(matrix, flank):
    """domain_oe: mean of the domain block; flank_oe: mean of the two blocks between the domain and its flanks in the
    upper triangle (upstream flank x domain, domain x downstream flank; the pileup is symmetric); NaN pixels left out."""
    n = matrix.shape[0]
    lo, hi = rescaled_block(n, flank)
    between = np.concatenate([matrix[:lo, lo:hi].ravel(), matrix[lo:hi, hi:].ravel()])
    with np.errstate(invalid='ignore'):
        return {'domain_oe': float(np.nanmean(matrix[lo:hi, lo:hi])) if np.isfinite(matrix[lo:hi, lo:hi]).any() else np.nan,
                'flank_oe': float(np.nanmean(between)) if np.isfinite(between).any() else np.nan,
                'block': [lo, hi]}


# ------------------------------------------------------------------------------------------------- loop domains

def gap(point, start, end):
    """Distance from a coordinate to an interval (0 inside it)."""
    return np.maximum(0, np.maximum(start - point, point - end))


def corner_pairs(domains, loops, max_offset, length_fraction):
    """Pairs (domain index, loop index, offset_start, offset_end, tolerance) of a domain and a loop whose anchors lie
    within min(max_offset, length_fraction x domain length) of the domain's start and end (Rao 2014 / Rao 2017 STAR
    Methods); the distance is from the corner coordinate to the anchor bin (0 inside it), the reading of the old
    loop_domains operator and its reference corner_rule.py. Cis loops on the domain's chromosome only."""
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

"""Site-pair helpers (site_pair_contacts): pairs of 1D sites as a loop set, motif orientation classes, the domain
relation of a pair. Plain numpy/pandas; no engine import.

Functions:
- `pairs_of`        every two sites of one set on a chromosome whose midpoints lie min..max apart (closed), the
                    upstream site as anchor 1 (coolpup.py pairwise mode, Flyamer 2020), with the pair's neighbour rank
                    (1 = adjacent sites, 2 = one site between them, ...)
- `cross_pairs_of`  one site of each of two sets, the same distance rule, the upstream site as anchor 1, each pair
                    once, a site in both sets never paired with itself (coolpup.py's bedpe of the A x B combinations)
- `count_pairs`     the number of pairs pairs_of (or cross_pairs_of with partners) gives, by motif class when the sites
                    carry strands, counted on the sorted midpoints by binary search without building the pairs
- `motif_class`     the orientation class of a pair from its two sites' motif strands (Rao 2014; the labels of
                    anchor_motif_orientation): convergent (+ then -), divergent (- then +), tandem_forward
                    (+ +), tandem_reverse (- -)
- `domain_relation` within (both site midpoints inside one domain), across, or none (a midpoint in no domain)
- `boundary_domains` the domains of a boundary table, boundary bin through boundary bin
- `motif_strands`   each site's motif strand read from the genome: the strand of the motif sites in the site itself
                    (the FIMO port of _motifs.py)"""
import numpy as np
import pandas as pd

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
CLASSES = ('auto', 'all', 'convergent', 'divergent', 'tandem', 'tandem_forward', 'tandem_reverse')
ORIENTED = ('convergent', 'divergent', 'tandem_forward', 'tandem_reverse')


def pairs_of(sites, min_distance, max_distance, max_rank=None):
    """All cis pairs of sites (sorted by midpoint) whose midpoint distance is in [min_distance, max_distance]; the
    sites' extra columns (strand) follow as strand1 / strand2. `rank` is the pair's neighbour rank along the chromosome
    (the number of sites from the upstream to the downstream one: 1 for adjacent sites); max_rank keeps ranks up to it."""
    out = []
    extra = 'strand' in sites.columns
    for chrom, group in sites.groupby('chrom', sort=False):
        group = group.assign(mid=(group.start + group.end) // 2).sort_values(['mid', 'start', 'end'])
        mids, starts, ends = group.mid.to_numpy(), group.start.to_numpy(), group.end.to_numpy()
        i, j = np.triu_indices(len(group), k=1)
        d = mids[j] - mids[i]
        keep = (d >= min_distance) & (d <= max_distance)
        if max_rank is not None:
            keep &= (j - i) <= int(max_rank)
        i, j = i[keep], j[keep]
        part = pd.DataFrame({'chrom1': chrom, 'start1': starts[i], 'end1': ends[i],
                             'chrom2': chrom, 'start2': starts[j], 'end2': ends[j], 'rank': (j - i).astype(np.int64)})
        if extra:
            s = group.strand.to_numpy()
            part['strand1'], part['strand2'] = s[i], s[j]
        out.append(part)
    cols = BEDPE + ['rank'] + (['strand1', 'strand2'] if extra else [])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def cross_pairs_of(sites, partners, min_distance, max_distance):
    """All cis pairs of one site of `sites` and one of `partners` whose midpoint distance is in [min, max]: the upstream
    site (smaller midpoint; the site of `sites` on a tie) is anchor 1, each pair once, no site paired with itself."""
    out = []
    extra = 'strand' in sites.columns and 'strand' in partners.columns
    for chrom, a in sites.groupby('chrom', sort=False):
        b = partners.loc[partners.chrom == chrom]
        if not len(b):
            continue
        a_mid, b_mid = ((a.start + a.end) // 2).to_numpy(), ((b.start + b.end) // 2).to_numpy()
        i, j = np.meshgrid(np.arange(len(a)), np.arange(len(b)), indexing='ij')
        i, j = i.ravel(), j.ravel()
        d = np.abs(b_mid[j] - a_mid[i])
        same = (a.start.to_numpy()[i] == b.start.to_numpy()[j]) & (a.end.to_numpy()[i] == b.end.to_numpy()[j])
        keep = (d >= min_distance) & (d <= max_distance) & ~same
        i, j = i[keep], j[keep]
        first = a_mid[i] <= b_mid[j]
        pick = lambda col: (np.where(first, a[col].to_numpy()[i], b[col].to_numpy()[j]),
                            np.where(first, b[col].to_numpy()[j], a[col].to_numpy()[i]))
        (s1, s2), (e1, e2) = pick('start'), pick('end')
        part = pd.DataFrame({'chrom1': chrom, 'start1': s1, 'end1': e1, 'chrom2': chrom, 'start2': s2, 'end2': e2})
        if extra:
            part['strand1'], part['strand2'] = pick('strand')
        out.append(part)
    cols = BEDPE + (['strand1', 'strand2'] if extra else [])
    frame = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)
    return frame.drop_duplicates(BEDPE).sort_values(['chrom1', 'start1', 'end1', 'start2', 'end2']).reset_index(drop=True)


def _mids(frame):
    return ((frame.start.to_numpy(np.int64) + frame.end.to_numpy(np.int64)) // 2)


def count_pairs(sites, min_distance, max_distance, partners=None):
    """{'all': n, and with a strand column on the sites (and the partners) each class of ORIENTED and 'no strand'}: the
    pairs pairs_of(sites, min, max) gives (or cross_pairs_of(sites, partners, min, max)), counted per chromosome on the
    sorted midpoints by binary search, without building the pairs. Cross pairs: every site of `sites` against every
    partner whose midpoint is min..max away, the upstream one first, less a site paired with itself and less the second
    copy of a pair of two sites present in both sets (the rows cross_pairs_of drops as duplicates)."""
    if partners is not None:
        return _count_cross(sites, partners, min_distance, max_distance)
    oriented = 'strand' in sites.columns
    out = dict.fromkeys(('all',) + (ORIENTED if oriented else ()), 0)
    for _, g in sites.groupby('chrom', sort=False):
        order = np.lexsort((g.end.to_numpy(), g.start.to_numpy(), _mids(g)))
        mids = _mids(g)[order]
        idx = np.arange(len(mids))
        lo = np.maximum(np.searchsorted(mids, mids + min_distance, side='left'), idx + 1)
        hi = np.maximum(np.searchsorted(mids, mids + max_distance, side='right'), lo)
        out['all'] += int((hi - lo).sum())
        if oriented:
            s = g.strand.astype(str).to_numpy()[order]
            for cls, (a, b) in zip(ORIENTED, (('+', '-'), ('-', '+'), ('+', '+'), ('-', '-'))):
                upto = np.concatenate([[0], np.cumsum(s == b)])           # downstream sites on strand b before k
                out[cls] += int((upto[hi] - upto[lo])[s == a].sum())
    if oriented:
        out['no strand'] = out['all'] - sum(out[c] for c in ORIENTED)
    return out


def _count_cross(sites, partners, min_distance, max_distance):
    total = 0
    for chrom, a in sites.groupby('chrom', sort=False):
        b = partners.loc[partners.chrom == chrom]
        if not len(b):
            continue
        am, bm = _mids(a), np.sort(_mids(b))
        lo, hi = np.searchsorted(bm, am + min_distance, side='left'), np.searchsorted(bm, am + max_distance, side='right')
        n = (hi - lo).sum()
        lo, hi = np.searchsorted(bm, am - max_distance, side='left'), np.searchsorted(bm, am - min_distance, side='right')
        n += (hi - lo).sum()
        if min_distance == 0:      # d = 0 counted on both sides
            n -= (np.searchsorted(bm, am, side='right') - np.searchsorted(bm, am, side='left')).sum()
        both = a.merge(b[['chrom', 'start', 'end']].drop_duplicates(), on=['chrom', 'start', 'end'])
        if min_distance == 0:      # a site in both sets with itself
            n -= len(both)
        # two sites both in both sets give one row twice (a x b and b x a), unless their midpoints tie (two rows,
        # the site of `sites` first in each)
        total += int(n) - count_pairs(both[['chrom', 'start', 'end']], max(min_distance, 1), max_distance)['all']
    return {'all': total}


def motif_class(strand1, strand2):
    """Orientation class of pairs from the motif strands of the upstream (1) and downstream (2) site; '' when a strand
    is not + or -."""
    s1, s2 = np.asarray(strand1, dtype=str), np.asarray(strand2, dtype=str)
    out = np.full(s1.shape, '', dtype=object)
    out[(s1 == '+') & (s2 == '-')] = 'convergent'
    out[(s1 == '-') & (s2 == '+')] = 'divergent'
    out[(s1 == '+') & (s2 == '+')] = 'tandem_forward'
    out[(s1 == '-') & (s2 == '-')] = 'tandem_reverse'
    return out


def in_class(classes, wanted):
    if wanted == 'all':
        return np.ones(len(classes), bool)
    if wanted == 'tandem':
        return np.isin(classes, ['tandem_forward', 'tandem_reverse'])
    return classes == wanted


def domain_relation(pairs, domains):
    """'within' when one domain holds both site midpoints (any domain of the set, nested ones included: the largest
    holding both decides), 'none' when a midpoint lies in no domain (before the first boundary, after the last, or in a
    gap between called domains), else 'across'. Domains are half-open [start, end); a site in a boundary bin shared by
    two domains (boundary_domains) lies in both."""
    m1 = ((pairs.start1 + pairs.end1) // 2).to_numpy()
    m2 = ((pairs.start2 + pairs.end2) // 2).to_numpy()
    within = np.zeros(len(pairs), bool)
    placed = np.zeros(len(pairs), bool)
    for chrom, d in domains.groupby('chrom', sort=False):
        sel = np.flatnonzero(pairs.chrom1.to_numpy() == chrom)
        if not sel.size:
            continue
        starts, ends = d.start.to_numpy(), d.end.to_numpy()
        order = np.argsort(starts)
        starts, ends = starts[order], ends[order]
        for k in sel:
            n1 = np.searchsorted(starts, m1[k], side='right')
            n2 = np.searchsorted(starts, m2[k], side='right')
            placed[k] = bool((ends[:n1] > m1[k]).any()) and bool((ends[:n2] > m2[k]).any())
            # domains starting at or before the upstream midpoint, ending after the downstream one
            within[k] = bool((ends[:n1] > m2[k]).any())
    return np.where(within, 'within', np.where(placed, 'across', 'none'))


def boundary_domains(boundaries, size):
    """Domains from a boundary table, each from one boundary bin through the next (both bins included: a pair anchored
    in the two boundary bins of one domain, the corner of a TAD, is within it), per chromosome; the stretches before
    the first and after the last boundary are in no domain. A boundary bin's width is its row's end - start, else
    `size`."""
    rows = []
    for chrom, g in boundaries.groupby(boundaries.chrom.astype(str), sort=False):
        g = g.drop_duplicates('start').sort_values('start')
        st = g.start.to_numpy(np.int64)
        en = g.end.to_numpy(np.int64) if 'end' in g.columns else st + size
        for i in range(len(st) - 1):
            rows.append((chrom, int(st[i]), int(en[i + 1])))
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end'])


def motif_strands(sites, genome, motif_path, threshold):
    """The motif strand of each site ('+', '-', or '' when it has no motif site or sites on both strands) and facts.

    1. FIMO 5.5.1 (_motifs.Fimo, the checked port) on the sites widened by the motif width - 1, clipped and merged,
       p < threshold, both strands; a motif site belongs to every site it overlaps by a base or more (the motif found
       in the peak: Bonev et al. 2017, FIMO in the peaks; motif sites in neighbouring peaks are theirs);
    2. unanimous: all the site's motif sites on '+' -> '+', all on '-' -> '-', else ''."""
    from _motifs import COORDS, FIMO_TOOL, orientation, scan_peaks, sites_in
    found, scanned, mapping = scan_peaks(sites, genome, motif_path, threshold, missing='raise', what='sites')
    peaks = sites[COORDS].assign(chrom=sites.chrom.astype(str).map(mapping)).reset_index(drop=True)
    motifs = sites_in(peaks, found)
    strand, score = found.strand.to_numpy(), found.score.to_numpy(float)
    out = np.array([{'+': '+', '-': '-'}.get(orientation(motifs.get(i, set()), 'unanimous', strand, score), '')
                    for i in range(len(peaks))], dtype=object)
    facts = {'motif': scanned['motif'], 'motif_alt': scanned['motif_alt'], 'motif_file': scanned['motif_file'],
             'p_threshold': threshold, 'rule': 'unanimous', 'n_motif_sites': int(len(found)),
             'n_sites_plus': int((out == '+').sum()), 'n_sites_minus': int((out == '-').sum()),
             'n_sites_unoriented': int((out == '').sum()),
             'tool': FIMO_TOOL}
    return out, facts

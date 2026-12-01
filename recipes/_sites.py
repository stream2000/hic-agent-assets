"""Site-pair helpers (site_pair_contacts): pairs of 1D sites as a loop set, motif orientation classes, the domain
relation of a pair. Plain numpy/pandas; no engine import.

Functions:
- `pairs_of`        every two sites of one set on a chromosome whose midpoints lie min..max apart (closed), the
                    upstream site as anchor 1 (coolpup.py pairwise mode, Flyamer 2020), with the pair's neighbour rank
                    (1 = adjacent sites, 2 = one site between them, ...)
- `cross_pairs_of`  one site of each of two sets, the same distance rule, the upstream site as anchor 1, each pair
                    once, a site in both sets never paired with itself (coolpup.py's bedpe of the A x B combinations)
- `motif_class`     the orientation class of a pair from its two sites' motif strands (Rao 2014; the labels of
                    anchor_motif_orientation): convergent (+ then -), divergent (- then +), tandem_forward
                    (+ +), tandem_reverse (- -)
- `domain_relation` within (both site midpoints inside one domain), across, or none (a midpoint in no domain)
- `boundary_domains` the domains of a boundary table, boundary bin through boundary bin
- `motif_strands`   each site's motif strand read from the genome, as anchor_motif_orientation reads an anchor's with
                    the site set as its own peaks (the FIMO port of _motifs.py)"""
from pathlib import Path

import numpy as np
import pandas as pd

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
CLASSES = ('all', 'convergent', 'divergent', 'tandem', 'tandem_forward', 'tandem_reverse')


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


def motif_strands(sites, genome, motif_path, threshold, flank_bins):
    """The motif strand of each site ('+', '-', or '' when it has no motif site or sites on both strands) and facts.

    A site's strand is read as anchor_motif_orientation reads an anchor's, with the site set as the peaks, on
    the sites themselves (anchor_motif_orientation with peaks = the sites, combine of one set,
    peak_rule any, rule unanimous):
    1. FIMO 5.5.1 (_motifs.Fimo, the checked port) on the sites widened by the motif width - 1, clipped and merged,
       p < threshold, both strands; a motif site belongs to every site it overlaps;
    2. each site widened by flank_bins x its own width on both sides takes the motif sites of every site it overlaps;
    3. unanimous: all those motif sites on '+' -> '+', all on '-' -> '-', else ''."""
    import bioframe
    from _hic import name_map
    from _motifs import COORDS, Fimo, open_genome, read_meme, scan_regions
    name, alt, P, nsites = read_meme(motif_path)
    fimo = Fimo(P, nsites)
    fa = open_genome(genome)          # a .2bit, or a FASTA with its .fai
    lengths = {k: len(fa[k]) for k in fa.keys()}
    mapping = name_map(sites.chrom.astype(str).unique(), list(lengths))
    peaks = sites[COORDS].assign(chrom=sites.chrom.astype(str).map(mapping)).reset_index(drop=True)
    missing = sorted(set(sites.chrom.astype(str)) - set(mapping))
    if missing:
        raise ValueError(f'the genome FASTA has no sequence for chromosomes {missing[:10]} of the sites')
    rows = []
    for chrom, start, end in scan_regions(peaks.drop_duplicates(), fimo.width, lengths)[COORDS].itertuples(index=False):
        seq = fa[chrom][int(start):int(end)]
        for s, e, strand, score, p, _ in fimo.scan(seq, threshold):
            rows.append((chrom, int(start) + s, int(start) + e, strand, score, p))
    found = pd.DataFrame(rows, columns=COORDS + ['strand', 'score', 'p_value'])
    found = found.drop_duplicates(COORDS + ['strand']).reset_index(drop=True)
    of_site = {}
    if len(found):
        hits = bioframe.overlap(peaks, found[COORDS], how='inner', return_index=True, return_input=False)
        for a, m in zip(hits['index'], hits['index_']):
            of_site.setdefault(int(a), set()).add(int(m))
    pad = (peaks.end - peaks.start) * int(flank_bins)
    wide = peaks.assign(start=(peaks.start - pad).clip(lower=0), end=peaks.end + pad)
    near = bioframe.overlap(wide, peaks, how='inner', return_index=True, return_input=False)
    motifs = {}
    for a, b in zip(near['index'], near['index_']):
        motifs.setdefault(int(a), set()).update(of_site.get(int(b), ()))
    strand = found.strand.to_numpy() if len(found) else np.array([], dtype=object)
    out = np.full(len(peaks), '', dtype=object)
    for i in range(len(peaks)):
        kinds = set(strand[sorted(motifs.get(i, ()))])
        if len(kinds) == 1:
            out[i] = kinds.pop()
    facts = {'motif': name, 'motif_alt': alt, 'motif_file': Path(motif_path).name, 'p_threshold': threshold,
             'flank_bins': int(flank_bins), 'rule': 'unanimous', 'n_motif_sites': int(len(found)),
             'n_sites_plus': int((out == '+').sum()), 'n_sites_minus': int((out == '-').sum()),
             'n_sites_unoriented': int((out == '').sum()),
             'tool': ('FIMO 5.5.1 scoring (numpy port, _motifs.Fimo): built-in DNA background made strand-symmetric, '
                      'pseudocount 0.1, PSSM range 1000, exact p-values, p < threshold, both strands')}
    return out, facts

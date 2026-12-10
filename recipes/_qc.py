"""QC family helpers (library_batches, replicate_scc). Runs inside the registered compute image.

Functions:
- map quality: label_bp, band_names, band_counts, cis and total raw contacts of a layer (cis_fraction)
- library batches: distances (L-infinity with the binomial noise of the largest-difference feature), best_cut; the
  pipeline QC beside a map (pipeline_stats reads pairtools, CustardPy and Juicer statistics; pipeline_qc,
  orientation_rows)
- replicate similarity: the hicreppy SCC per chromosome, h by resolution, the length-weighted genome value.
Plain functions."""
import itertools
import re

import cooler
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

# The Juicer/4DN long-range edge used by library_batches (the lower limit is inclusive).
LONG_RANGE_BP = 20_000

FLOAT_PIXELS = ('the count column holds non-integer values (author-corrected or normalised signal, not ligation counts): '
                'the contacts are float sums of the stored values')


def float_pixels(clr):
    with clr.open('r') as h5:
        return not np.issubdtype(h5['pixels/count'].dtype, np.integer)


def label_bp(bp):
    """20000 -> 20kb, 1000000 -> 1mb: the band names of the distance shares."""
    return f"{bp // 1_000_000}mb" if bp % 1_000_000 == 0 else f"{bp // 1000}kb"


def band_names(edges):
    return ([f"lt_{label_bp(edges[0])}"] + [f"{label_bp(a)}_{label_bp(b)}" for a, b in zip(edges, edges[1:])]
            + [f"ge_{label_bp(edges[-1])}"])


def band_counts(clr, chroms, edges, chunksize=5_000_000):
    """Raw contacts of the cis pixels of `chroms` by distance band (distance = difference of the two bin starts, 0 on
    the diagonal; band i holds edges[i-1] <= distance < edges[i]); the stored upper triangle, diagonal included."""
    res, bands = clr.binsize, np.zeros(len(edges) + 1, dtype=np.float64)
    with clr.open("r") as h5:
        pixels, offset = h5["pixels"], h5["indexes/bin1_offset"]
        for chrom in chroms:
            lo, hi = clr.extent(chrom)
            first, last = int(offset[lo]), int(offset[hi])
            for start in range(first, last, chunksize):
                stop = min(start + chunksize, last)
                bin1, bin2 = pixels["bin1_id"][start:stop], pixels["bin2_id"][start:stop]
                count = pixels["count"][start:stop]
                cis = bin2 < hi
                distance = (bin2[cis].astype(np.int64) - bin1[cis]) * res
                band = np.searchsorted(np.asarray(edges), distance, side="right")
                bands += np.bincount(band, weights=count[cis], minlength=len(edges) + 1)
    return bands if float_pixels(clr) else bands.astype(np.int64)


def cis_total(clr, chunksize=20_000_000):
    """(cis, total) raw contacts over every pixel of the layer (cis = both bins on one chromosome, diagonal included)."""
    chrom = pd.Categorical(clr.bins()['chrom'][:], categories=list(clr.chromnames)).codes.astype(np.int64)
    cis = total = 0
    with clr.open('r') as h5:
        px = h5['pixels']
        for lo in range(0, int(clr.info['nnz']), chunksize):
            count = px['count'][lo:lo + chunksize]
            same = chrom[px['bin1_id'][lo:lo + chunksize]] == chrom[px['bin2_id'][lo:lo + chunksize]]
            cis += count[same].sum()
            total += count.sum()
    kind = float if float_pixels(clr) else int
    return kind(cis), kind(total)


def coarsest_layer(uri):
    """(cooler, uri) of the coarsest resolution of the same .mcool, else the map as given."""
    path = uri.split('::', 1)[0]
    try:
        groups = [g for g in cooler.fileops.list_coolers(path) if g.startswith('/resolutions/')]
    except Exception:
        groups = []
    if not groups:
        return cooler.Cooler(uri), uri
    chosen = f"{path}::{max(groups, key=lambda g: int(g.rsplit('/', 1)[1]))}"
    return cooler.Cooler(chosen), chosen


# ----------------------------------------------------------------------------------------- pipeline QC beside the map
# One reader for the statistics a pipeline leaves beside its map (pipeline_stats):
# - pairtools dedup --output-stats: `key<TAB>value` lines (CustardPy custardpy_cooler_subfunc.sh:34-37,
#   qc_report/pairtools_dedup.stats.txt), with the deduplicated cis pairs by distance and strand (`dist_freq/<lo>-<hi>/
#   <strands>`);
# - CustardPy's table qc_report/mapping_stats.txt, made from that file by get_qc.py (subfunc.sh:43): the same counts by
#   label, no distances;
# - Juicer's statistics (juicer.sh: inter.txt from the read pairs, duplicates and LibraryComplexity, copied to
#   inter_30.txt, to which `pre -s` adds the contacts of the MAPQ >= 30 map): `Label: 1,234 (x% / y%)` lines.
PAIRTOOLS_KEYS = ('total', 'total_unmapped', 'total_mapped', 'total_dups', 'total_nodups', 'cis', 'trans', 'cis_1kb+')
MAPPING_STATS_LABELS = {      # get_qc.py:20-56, the row labels of each count
    'Total Read Pairs': 'total', 'Unmapped Read Pairs': 'total_unmapped', 'Mapped Read Pairs': 'total_mapped',
    'PCR Dup Read Pairs': 'total_dups', 'No-Dup Read Pairs': 'total_nodups', 'No-Dup Cis Read Pairs': 'cis',
    'No-Dup Trans Read Pairs': 'trans', 'No-Dup Cis Read Pairs >= 1kb': 'cis_1kb+'}
JUICER_LABELS = ('Sequenced Read Pairs', 'Alignable (Normal+Chimeric Paired)', 'Unique Reads', 'PCR Duplicates',
                 'Optical Duplicates', 'Hi-C Contacts', 'Inter-chromosomal', 'Intra-chromosomal')
PIPELINE_QC = ('pairs_total', 'mapped_fraction', 'dup_fraction', 'valid_pairs', 'valid_fraction', 'pairs_cis_fraction')
# what each column is in each format (the facts name the format and file of each sample)
QC_FIELDS = {
    'pairtools': dict(pairs_total='total', mapped_fraction='total_mapped / total',
                      dup_fraction='total_dups / total_mapped (summary/frac_dups)',
                      valid_pairs='trans + cis_1kb+', valid_fraction='(trans + cis_1kb+) / total_nodups',
                      pairs_cis_fraction='cis / (cis + trans) (summary/frac_cis)'),
    'mapping_stats': dict(pairs_total='Total Read Pairs', mapped_fraction='Mapped Read Pairs / Total Read Pairs',
                          dup_fraction='PCR Dup Read Pairs / Mapped Read Pairs',
                          valid_pairs='No-Dup Cis Read Pairs >= 1kb + No-Dup Trans Read Pairs',
                          valid_fraction='that sum / No-Dup Read Pairs',
                          pairs_cis_fraction='No-Dup Cis Read Pairs / (No-Dup Cis + No-Dup Trans Read Pairs)'),
    'juicer': dict(pairs_total='Sequenced Read Pairs',
                   mapped_fraction='Alignable (Normal+Chimeric Paired) / Sequenced Read Pairs (before the MAPQ filter)',
                   dup_fraction='(PCR Duplicates + Optical Duplicates) / (Unique Reads + PCR + Optical Duplicates)',
                   valid_pairs='Hi-C Contacts (unique pairs, MAPQ >= 30 in inter_30.txt, not within one fragment)',
                   valid_fraction='Hi-C Contacts / Unique Reads',
                   pairs_cis_fraction='Intra-chromosomal / (Intra- + Inter-chromosomal)')}
# Pair orientation by distance as MultiQC's pairtools module reports it (MultiQC 1.24, modules/pairtools/utils.py):
# each dist_freq range goes to the band holding its geometric mean (0 for a range from 0, the lower end for the open
# last one; utils.py:87-97, 201-203), the bands cut at these edges (utils.py:115), the strands named as in
# params.yml (++ FF, +- FR, -+ RF, -- RR; FR = inward, RF = outward).
ORIENTATION_EDGES = (0, 100, 500, 1000, 2000, 5000, 10000, 15000, 20000)
QC_FORMATS = {'pairtools': 'the pairtools stats', 'mapping_stats': "CustardPy's mapping_stats.txt",
              'juicer': "Juicer's statistics"}
STRANDS = {'++': 'ff', '+-': 'fr', '-+': 'rf', '--': 'rr'}


def _bp(bp):
    return f'{bp}bp' if bp < 1000 else label_bp(bp) if bp % 1000 == 0 else f'{bp / 1000:g}kb'


ORIENTATION_BANDS = ([f'{_bp(a)}_{_bp(b)}' if a else f'lt_{_bp(b)}' for a, b in zip(ORIENTATION_EDGES[:-1],
                                                                                  ORIENTATION_EDGES[1:])]
                     + [f'ge_{_bp(ORIENTATION_EDGES[-1])}'])


def _count(text):
    return int(float(text.replace(',', '')))


def pipeline_stats(path):
    """(format, {field: count}, orientation) of a pipeline's statistics file: format 'pairtools' (dedup stats: the
    PAIRTOOLS_KEYS; orientation {band: {ff, fr, rf, rr}} of the deduplicated cis pairs, None when it has no dist_freq
    lines), 'mapping_stats' (CustardPy's table, by its labels mapped to the pairtools keys) or 'juicer' (the
    JUICER_LABELS); ValueError naming what is missing for any other file."""
    pairs, table, juicer, dist = {}, {}, {}, {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) == 2 and parts[0] in PAIRTOOLS_KEYS:
                pairs[parts[0]] = _count(parts[1])
                continue
            if len(parts) == 2 and parts[0].startswith('dist_freq/'):
                key = parts[0].split('/')
                if len(key) == 3 and key[2] in STRANDS:
                    lo, _, hi = key[1].rstrip('+').partition('-')
                    lo, hi = int(lo), (int(hi) if hi else None)
                    middle = 0 if lo == 0 else lo if hi is None else (lo * hi) ** 0.5
                    band = ORIENTATION_BANDS[int(np.searchsorted(ORIENTATION_EDGES, middle, side='right')) - 1]
                    counts = dist.setdefault(band, dict.fromkeys(STRANDS.values(), 0))
                    counts[STRANDS[key[2]]] += _count(parts[1])
                continue
            label = re.match(r'^(.*?)\s{2,}([\d,]+)\s+[\d.]+%\s*$', line)
            if label and label[1].strip() in MAPPING_STATS_LABELS:
                table[MAPPING_STATS_LABELS[label[1].strip()]] = _count(label[2])
                continue
            label = re.match(r'^\s*([^:]+?):\s+([\d,]+)(\s|$)', line)
            if label and label[1] in JUICER_LABELS:
                juicer.setdefault(label[1], _count(label[2]))
    for kind, counts, keys in (('pairtools', pairs, PAIRTOOLS_KEYS), ('mapping_stats', table, PAIRTOOLS_KEYS),
                               ('juicer', juicer, JUICER_LABELS)):
        if counts and all(k in counts for k in keys):
            return kind, counts, ({b: dist[b] for b in ORIENTATION_BANDS if b in dist} or None
                                  if kind == 'pairtools' else None)
    seen = max((pairs, PAIRTOOLS_KEYS), (table, PAIRTOOLS_KEYS), (juicer, JUICER_LABELS), key=lambda x: len(x[0]))
    missing = [k for k in seen[1] if k not in seen[0]]
    raise ValueError(f'{path}: not a pairtools dedup stats file, a CustardPy mapping_stats.txt or Juicer statistics '
                     f'(no {", ".join(missing)})')


def pipeline_qc(kind, c):
    """The library's pipeline QC from pipeline_stats (QC_FIELDS gives each column in each format). pairtools and
    CustardPy: pairs_total = all read pairs parsed; mapped_fraction = pairs with both sides mapped (MAPQ >= 30 in
    CustardPy) / all (get_qc.py:25-28); dup_fraction = duplicates / mapped pairs (pairtools summary/frac_dups;
    get_qc.py:29-30 prints them over all pairs); valid_pairs = trans + cis >= 1 kb of the deduplicated pairs,
    valid_fraction = valid_pairs / deduplicated pairs (get_qc.py:51-52); pairs_cis_fraction = cis / (cis + trans) of
    the deduplicated pairs (pairtools summary/frac_cis). Juicer: the same questions from its own lines (alignable
    pairs before the MAPQ filter; duplicates over alignable pairs, which are the unique pairs and both duplicate
    kinds; valid pairs = Hi-C Contacts, the unique pairs past the MAPQ filter and not within one restriction
    fragment)."""
    ratio = lambda a, b: a / b if b else np.nan
    if kind == 'juicer':
        dups = c['PCR Duplicates'] + c['Optical Duplicates']
        intra, inter = c['Intra-chromosomal'], c['Inter-chromosomal']
        return dict(pairs_total=c['Sequenced Read Pairs'],
                    mapped_fraction=ratio(c['Alignable (Normal+Chimeric Paired)'], c['Sequenced Read Pairs']),
                    dup_fraction=ratio(dups, c['Unique Reads'] + dups),
                    valid_pairs=c['Hi-C Contacts'], valid_fraction=ratio(c['Hi-C Contacts'], c['Unique Reads']),
                    pairs_cis_fraction=ratio(intra, intra + inter))
    valid = c['trans'] + c['cis_1kb+']
    return dict(pairs_total=c['total'], mapped_fraction=ratio(c['total_mapped'], c['total']),
                dup_fraction=ratio(c['total_dups'], c['total_mapped']), valid_pairs=valid,
                valid_fraction=ratio(valid, c['total_nodups']), pairs_cis_fraction=ratio(c['cis'], c['cis'] + c['trans']))


def orientation_rows(orientation):
    """[{band, min_bp, max_bp, pairs, ff, fr, rf, rr, ff_share, fr_share, rf_share, rr_share}] of every band, from
    pipeline_stats' orientation ({band: counts}); the shares empty in a band with no pair, every count empty when
    `orientation` is None (no distances in the file)."""
    rows = []
    for i, band in enumerate(ORIENTATION_BANDS):
        counts = (dict.fromkeys(STRANDS.values(), np.nan) if orientation is None else
                  orientation.get(band, dict.fromkeys(STRANDS.values(), 0)))
        n = sum(counts.values())
        rows.append(dict(band=band, min_bp=ORIENTATION_EDGES[i],
                         max_bp=ORIENTATION_EDGES[i + 1] if i + 1 < len(ORIENTATION_EDGES) else np.nan, pairs=n,
                         **counts, **{f'{k}_share': (v / n if n > 0 else np.nan) for k, v in counts.items()}))
    return rows


def distances(samples, features, data):
    """L-infinity distance between samples (the largest difference of any share) and the binomial standard deviation of
    the share difference at that feature, sqrt(p (1-p) (1/n_a + 1/n_b))."""
    n = len(samples)
    dist, noise = np.zeros((n, n)), np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        best, sd = -1.0, 0.0
        for f in features:
            (a, _, na), (b, _, nb) = data[samples[i]][f], data[samples[j]][f]
            diff = abs(a - b)
            if diff > best:
                p = (a + b) / 2
                best = diff
                sd = float(np.sqrt(max(p * (1 - p), 0) * (1 / max(na, 1) + 1 / max(nb, 1))))
        dist[i, j] = dist[j, i] = best
        noise[i, j] = noise[j, i] = sd
    return dist, noise


def best_cut(dist, noise, z, gap_factor=2.0):
    """The single-linkage cut into k = 2 .. n/2 groups whose groups are clean (min_across > max_within, min_across >=
    gap_factor x max_within, min_across > z x the largest counting noise across) with the largest gap; None if none.
    Returns (labels, max_within, min_across)."""
    n = len(dist)
    tree = linkage(squareform(dist, checks=False), method='single')
    best = None
    for k in range(2, max(2, n // 2) + 1):
        if k >= n:
            break
        labels = fcluster(tree, k, criterion='maxclust')
        same = labels[:, None] == labels[None, :]
        within, across = dist[same & ~np.eye(n, dtype=bool)], dist[~same]
        if not len(across):
            continue
        max_within = float(within.max()) if len(within) else 0.0
        min_across = float(across.min())
        if min_across > max_within and min_across >= gap_factor * max_within and min_across > z * float(noise[~same].max()):
            gap = min_across - max_within
            if best is None or gap > best[3]:
                best = (labels, max_within, min_across, gap)
    return best and best[:3]


# ------------------------------------------------------------------------------------------------------- HiCRep SCC
# HiCRep's smoothing radius per resolution (bins), trained on deep H1 ESC replicates (Yang et al. 2017, Genome Res
# 27:1939, Methods "Selection of smoothing parameter": h = 20, 11, 5, 3, 1, 0 at 10, 25, 40, 100, 500 kb, 1 Mb).
H_BY_RESOLUTION = {10_000: 20, 25_000: 11, 40_000: 5, 100_000: 3, 500_000: 1, 1_000_000: 0}


def h_for(bin_size):
    nearest = min(H_BY_RESOLUTION, key=lambda r: abs(np.log(r) - np.log(bin_size)))
    how = (f'Yang 2017 trained value at {nearest // 1000} kb' if nearest == bin_size
           else f'Yang 2017 trained value at {nearest // 1000} kb, the nearest trained resolution to {bin_size // 1000} kb')
    return H_BY_RESOLUTION[nearest], how


def smoothed(clr, chrom, weight, window, h):
    """hicreppy: the chromosome's sparse balanced matrix (non-finite pixels set to 0), diagonals beyond the window
    trimmed (hicrep.cu.diag_trim), 2D mean filter of radius h (hicrep.cu.smooth)."""
    from hicreppy import hicrep
    a = clr.matrix(balance=weight, sparse=True).fetch(chrom).tocsr()
    a.data[~np.isfinite(a.data)] = 0
    a.eliminate_zeros()
    a = hicrep.cu.diag_trim(a.todia(), window + 1).tocoo()
    return hicrep.cu.smooth(a, h)


def scc_rows(coolers, names, chroms, weight, max_dist, h, branch):
    """Rows of every unordered sample pair: SCC per chromosome (hicrep.get_scc over diagonals up to max_dist // bin
    size) and chrom ALL = the chromosome-length-weighted mean over the chromosomes computed; a chromosome with no more
    bins than the window has no SCC and is left out of ALL."""
    from hicreppy import hicrep
    res = coolers[names[0]].binsize
    window = int(max_dist) // int(res)
    rows, lengths, short = [], {}, {}
    smooth = {}
    for chrom in chroms:
        n_bins = len(coolers[names[0]].bins().fetch(chrom))
        lengths[chrom] = int(coolers[names[0]].chromsizes[chrom])
        if n_bins <= window:
            short[chrom] = (f'{window + 1} bins needed for SCC over a {int(max_dist):,} bp window at {res:,} bp bins, '
                            f'{n_bins} given')
            continue
        smooth[chrom] = {s: smoothed(coolers[s], chrom, weight, window, h) for s in names}
    used = [c for c in chroms if c not in short]
    left = '; '.join(f'{c} ({v})' for c, v in short.items())
    for a, b in itertools.combinations(names, 2):
        values = []
        for chrom in chroms:
            v = float(hicrep.get_scc(smooth[chrom][a], smooth[chrom][b], window)) if chrom in smooth else np.nan
            values.append(v)
            rows.append(dict(branch=branch, sample_a=a, sample_b=b, chrom=chrom, scc=v, chrom_length=lengths[chrom],
                             not_evaluable=short.get(chrom, '')))
        keep = [(v, lengths[c]) for v, c in zip(values, chroms) if c in used]
        rows.append(dict(branch=branch, sample_a=a, sample_b=b, chrom='ALL',
                         scc=float(np.average([v for v, _ in keep], weights=[w for _, w in keep])) if keep else np.nan,
                         chrom_length=int(sum(w for _, w in keep)), not_evaluable='' if keep else 'no chromosome computed',
                         left_out=left))
    return rows, short

"""QC family helpers (library_batches, replicate_scc). Runs inside the registered compute image.

Functions:
- map quality: label_bp, band_names, band_counts, cis and total raw contacts of a layer (cis_fraction)
- library batches: distances (L-infinity with the binomial noise of the largest-difference feature), best_cut; the
  pipeline QC beside a map (pipeline_counts from pairtools or CustardPy stats, pipeline_qc)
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
# The counts a pairtools-based pipeline leaves beside its map. pairtools dedup --output-stats writes `key<TAB>value`
# lines (CustardPy custardpy_cooler_subfunc.sh:34-37, qc_report/pairtools_dedup.stats.txt); CustardPy's table
# qc_report/mapping_stats.txt is made from that file by get_qc.py (subfunc.sh:43) and gives the same counts by label.
PAIRTOOLS_KEYS = ('total', 'total_unmapped', 'total_mapped', 'total_dups', 'total_nodups', 'cis', 'trans', 'cis_1kb+')
MAPPING_STATS_LABELS = {      # get_qc.py:20-56, the row labels of each count
    'Total Read Pairs': 'total', 'Unmapped Read Pairs': 'total_unmapped', 'Mapped Read Pairs': 'total_mapped',
    'PCR Dup Read Pairs': 'total_dups', 'No-Dup Read Pairs': 'total_nodups', 'No-Dup Cis Read Pairs': 'cis',
    'No-Dup Trans Read Pairs': 'trans', 'No-Dup Cis Read Pairs >= 1kb': 'cis_1kb+'}
PIPELINE_QC = ('pairs_total', 'mapped_fraction', 'dup_fraction', 'valid_pairs', 'valid_fraction', 'pairs_cis_fraction')


def pipeline_counts(path):
    """{pairtools key: count} of PAIRTOOLS_KEYS from a pairtools dedup stats file or CustardPy's mapping_stats.txt;
    ValueError naming what is missing for any other file."""
    counts = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) == 2 and parts[0] in PAIRTOOLS_KEYS:
                counts[parts[0]] = int(float(parts[1]))
                continue
            label = re.match(r'^(.*?)\s{2,}([\d,]+)\s+[\d.]+%\s*$', line)
            if label and label[1].strip() in MAPPING_STATS_LABELS:
                counts[MAPPING_STATS_LABELS[label[1].strip()]] = int(label[2].replace(',', ''))
    missing = [k for k in PAIRTOOLS_KEYS if k not in counts]
    if missing:
        raise ValueError(f'{path}: not a pairtools dedup stats file or a CustardPy mapping_stats.txt '
                         f'(no {", ".join(missing)})')
    return counts


def pipeline_qc(counts):
    """The library's pipeline QC from its pairtools counts: pairs_total = all read pairs parsed; mapped_fraction =
    pairs with both sides mapped (MAPQ >= 30 in CustardPy) / all (get_qc.py:25-28); dup_fraction = PCR duplicates /
    mapped pairs (pairtools summary/frac_dups; get_qc.py:29-30 prints them over all pairs); valid_pairs = trans + cis
    >= 1 kb of the deduplicated pairs, valid_fraction = valid_pairs / deduplicated pairs (get_qc.py:51-52);
    pairs_cis_fraction = cis / (cis + trans) of the deduplicated pairs (pairtools summary/frac_cis)."""
    c = counts
    valid = c['trans'] + c['cis_1kb+']
    return dict(pairs_total=c['total'],
                mapped_fraction=c['total_mapped'] / c['total'] if c['total'] else np.nan,
                dup_fraction=c['total_dups'] / c['total_mapped'] if c['total_mapped'] else np.nan,
                valid_pairs=valid,
                valid_fraction=valid / c['total_nodups'] if c['total_nodups'] else np.nan,
                pairs_cis_fraction=c['cis'] / (c['cis'] + c['trans']) if c['cis'] + c['trans'] else np.nan)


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

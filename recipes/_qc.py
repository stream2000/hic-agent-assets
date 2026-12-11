"""QC family helpers (library_batches, replicate_scc). Runs inside the registered compute image.

Functions:
- map quality: label_bp, band_names, band_counts, cis and total raw contacts of a layer (cis_fraction)
- library batches: distances (L-infinity with the binomial noise of the largest-difference feature), best_cut; the
  pipeline QC beside a map (pipeline_stats reads pairtools, CustardPy and Juicer statistics; pipeline_qc,
  orientation_rows)
- replicate similarity: the hicreppy SCC per chromosome, h by resolution, the length-weighted genome value.
Plain functions."""
import itertools

import cooler
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from _pipeline_qc import (ORIENTATION_BANDS, ORIENTATION_EDGES, PIPELINE_QC, QC_FIELDS, QC_FORMATS,  # noqa: F401
                          STRANDS, label_bp, pipeline_qc, pipeline_stats)

# The Juicer/4DN long-range edge used by library_batches (the lower limit is inclusive).
LONG_RANGE_BP = 20_000

FLOAT_PIXELS = ('the count column holds non-integer values (author-corrected or normalised signal, not ligation counts): '
                'the contacts are float sums of the stored values')


def float_pixels(clr):
    with clr.open('r') as h5:
        return not np.issubdtype(h5['pixels/count'].dtype, np.integer)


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


def map_counts(task):
    """(path, read_from, limits): one map's raw counts for library_batches: (uri of the coarsest layer read, cis, total
    over it (cis_total), contacts of the bound layer by sub-band of `limits` (band_counts)). One map, so a process pool
    can read several side by side."""
    path, read_from, limits = task
    fine = cooler.Cooler(path)
    coarse, uri = coarsest_layer(read_from)     # the map's own file (read_job)
    cis, total = cis_total(coarse)
    return uri, cis, total, band_counts(fine, list(fine.chromnames), limits)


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
# The reader of the statistics a pipeline leaves beside its map is _pipeline_qc (standard library only, so hicrun
# reads the same numbers on the host: compare's library problem).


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


def scc_rows(coolers, names, chroms, weight, max_dist, h, branch, nproc=1):
    """Rows of every unordered sample pair: SCC per chromosome (hicrep.get_scc over diagonals up to max_dist // bin
    size) and chrom ALL = the chromosome-length-weighted mean over the chromosomes computed; a chromosome with no more
    bins than the window has no SCC and is left out of ALL. The chromosomes are independent: with nproc > 1 each is
    read, smoothed and scored in its own spawned worker (a fresh interpreter, as _hic.balance_with), longest first,
    and the rows are assembled in the serial order, so the table is that of nproc 1."""
    res = coolers[names[0]].binsize
    window = int(max_dist) // int(res)
    rows, lengths, short = [], {}, {}
    for chrom in chroms:
        n_bins = len(coolers[names[0]].bins().fetch(chrom))
        lengths[chrom] = int(coolers[names[0]].chromsizes[chrom])
        if n_bins <= window:
            short[chrom] = (f'{window + 1} bins needed for SCC over a {int(max_dist):,} bp window at {res:,} bp bins, '
                            f'{n_bins} given')
    used = [c for c in chroms if c not in short]
    uris = {s: coolers[s].uri for s in names}
    tasks = [(uris, names, chrom, weight, window, h) for chrom in sorted(used, key=lengths.get, reverse=True)]
    nproc = max(1, min(int(nproc), len(tasks)))
    if nproc > 1:
        import multiprocess
        with multiprocess.get_context('spawn').Pool(nproc) as pool:
            done = pool.map(chromosome_scc, tasks, chunksize=1)
    else:
        done = map(chromosome_scc, tasks)
    scc = {task[2]: values for task, values in zip(tasks, done)}
    left = '; '.join(f'{c} ({v})' for c, v in short.items())
    for a, b in itertools.combinations(names, 2):
        values = []
        for chrom in chroms:
            v = scc[chrom][(a, b)] if chrom in scc else np.nan
            values.append(v)
            rows.append(dict(branch=branch, sample_a=a, sample_b=b, chrom=chrom, scc=v, chrom_length=lengths[chrom],
                             not_evaluable=short.get(chrom, '')))
        keep = [(v, lengths[c]) for v, c in zip(values, chroms) if c in used]
        rows.append(dict(branch=branch, sample_a=a, sample_b=b, chrom='ALL',
                         scc=float(np.average([v for v, _ in keep], weights=[w for _, w in keep])) if keep else np.nan,
                         chrom_length=int(sum(w for _, w in keep)), not_evaluable='' if keep else 'no chromosome computed',
                         left_out=left))
    return rows, short


def chromosome_scc(task):
    """{(a, b): SCC} of every pair of the maps on one chromosome: each map smoothed once, then hicrep.get_scc."""
    from hicreppy import hicrep
    uris, names, chrom, weight, window, h = task
    smooth = {s: smoothed(cooler.Cooler(uris[s]), chrom, weight, window, h) for s in names}
    return {(a, b): float(hicrep.get_scc(smooth[a], smooth[b], window)) for a, b in itertools.combinations(names, 2)}

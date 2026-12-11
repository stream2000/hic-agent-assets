"""Split-half maps: one map's read pairs divided into two complementary halves by binomial thinning, each half balanced
like the source, so a reading can be made on one half and checked on the other (within-map reproducibility when a
condition has one map).

Thinning. Every cis pixel's count c is split into h1 ~ Binomial(c, 1/2) and h2 = c - h1 (numpy Generator PCG64, seeded
once, chromosomes in the map's order): the two halves hold disjoint halves of the read pairs, each a Poisson thinning
of the map at half depth (the pseudoreplicate of ENCODE practice, Landt et al. 2012 Genome Res 22:1813, made by
dividing reads at random). Trans pixels are left out: the readings that use the halves are cis (eigenvector, saddle).
Balancing: each half is ICE-balanced per chromosome (cooler balance --cis-only) into `weight` with the filter and
convergence settings recorded on the source weight column, as the equal-depth draw (map_draw, _maps.balance_like) is.
Each fit starts from flat weights, as the CLI does: a start from the source's weights did not shorten it (a genome-wide
source fit sits near another fixed point; on a 100 kb map 274 passes against 235 from flat weights on one chromosome).
The fit reads each chromosome's pixels once into memory and repeats cooler 0.9.3's cis-only passes there (_cis_fit: the
same chunks, filters, products, bincounts and order of sums, so the weights are the same bit for bit); cooler still
applies its filters, convergence rule and storage. cooler reads the pixels from disk at every pass, which took minutes
to tens of minutes per half on sparse large maps (e.g. hundreds of passes per chromosome).

Used by compartment_eigenvector and compartment_strength (split_half) and by the compartment_comparison query; built
to serve any reading that needs a discover-on-one-half, read-on-the-other check."""
from pathlib import Path

import cooler
import numpy as np

import cooler.balance as _ice
from cooler.core import get
from cooler.parallel import partition

from _hic import balance_copy, weight_attrs
from _maps import BALANCE_KEYS, _reject_fractional

CHUNK = 10_000_000


def split_cis(clr, chroms, seed, path1, path2):
    """Write the two complementary cis halves of `clr` over `chroms` to path1 and path2 (unbalanced). Returns
    {chrom: {source, half1, half2}} contact counts."""
    _reject_fractional(clr)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    counts, parts = {}, ([], [])
    for chrom in clr.chromnames:
        if chrom not in chroms:
            continue
        pixels = clr.matrix(balance=False, as_pixels=True, join=False).fetch(chrom)
        c = pixels['count'].to_numpy(np.int64)
        h1 = rng.binomial(c, 0.5)
        h2 = c - h1
        for half, values, store in ((1, h1, parts[0]), (2, h2, parts[1])):
            keep = values > 0
            store.append(pixels.loc[keep, ['bin1_id', 'bin2_id']].assign(count=values[keep]).reset_index(drop=True))
        counts[chrom] = {'source': int(c.sum()), 'half1': int(h1.sum()), 'half2': int(h2.sum())}
    for path, chunks in ((path1, parts[0]), (path2, parts[1])):
        cooler.create_cooler(str(path), bins, iter(chunks), ordered=True)
    return counts


def _cis_fit(bias, clr, spans, filters, chunksize, map, tol, max_iters, rescale_marginals, use_lock):
    """cooler 0.9.3 balance._balance_cisonly with each chromosome's filtered pixels held in memory: per pass the same
    chunks (partition of the chromosome's pixel range by chunksize), the same product vec[bin1] * vec[bin2] * data, the
    same two bincounts per chunk added in chunk order onto zeros, the same scaling and convergence test. When
    _FIT_THREADS > 1, chunks are evaluated across a thread pool and reduced in chunk order, giving bit-identical
    weights with multi-core speed."""
    from concurrent.futures import ThreadPoolExecutor
    from functools import reduce
    from operator import add
    chroms = clr.chroms()['name'][:]
    chrom_offsets = clr._load_dset('indexes/chrom_offset')
    bin1_offsets = clr._load_dset('indexes/bin1_offset')
    scales = np.ones(len(chroms))
    variances = np.full_like(scales, np.nan)
    n_bins = len(bias)
    max_threads = max(1, int(_FIT_THREADS))

    def _one(cd):
        c, d = cd
        return _ice._marginalize(c, _ice._timesouterproduct(bias, c, d))

    executor = ThreadPoolExecutor(max_workers=max_threads) if max_threads > 1 else None
    try:
        for cid, (lo, hi) in enumerate(zip(chrom_offsets[:-1], chrom_offsets[1:])):
            _ice.logger.info(chroms[cid])
            plo, phi = bin1_offsets[lo], bin1_offsets[hi]
            chunks = []
            with clr.open('r') as grp:       # the chunks cooler's chunkgetter reads at every pass, read once
                bins = get(grp['bins'], as_dict=True)
                spans = [get(grp['pixels'], a, b, as_dict=True) for a, b in partition(plo, phi, chunksize)]
            for pixels in spans:
                chunk = {'bins': bins, 'pixels': pixels}
                data = _ice._init(chunk)
                for f in filters:
                    data = f(chunk, data)
                chunks.append((chunk, data))
            use_pool = executor is not None and len(chunks) > 1
            var = np.nan
            for _ in range(max_iters):
                parts = executor.map(_one, chunks) if use_pool else (_one(cd) for cd in chunks)
                marg = reduce(add, parts, np.zeros(n_bins))
                marg = marg[lo:hi]
                nzmarg = marg[marg != 0]
                if not len(nzmarg):
                    bias[lo:hi] = np.nan
                    var = 0.0
                    break
                marg = marg / nzmarg.mean()
                marg[marg == 0] = 1
                bias[lo:hi] /= marg
                var = nzmarg.var()
                _ice.logger.info(f'variance is {var}')
                if var < tol:
                    break
            else:
                import warnings
                warnings.warn(f'Iteration limit reached without convergence on {chroms[cid]}.', _ice.ConvergenceWarning)
            scale = nzmarg.mean()
            w = bias[lo:hi]
            w[w == 0] = np.nan
            scales[cid] = scale
            variances[cid] = var
            if rescale_marginals:
                bias[lo:hi] /= np.sqrt(scale)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    return bias, scales, variances


# A genome-wide fit holds every filtered pixel in memory (about 30 bytes each: bin ids, count, data); above this many
# stored pixels it reads them from disk at every pass as cooler does.
GENOME_FIT_MAX_PIXELS = 400_000_000
_FIT_THREADS = 1


def _genome_fit(bias, clr, spans, filters, chunksize, map, tol, max_iters, rescale_marginals, use_lock):
    """cooler 0.9.3 balance._balance_genomewide with the filtered pixels held in memory: per pass the same chunks (the
    spans cooler partitions the pixels into), the same product vec[bin1] * vec[bin2] * data, the same two bincounts per
    chunk added in chunk order onto zeros, the same scaling and convergence test, so the weights are the same bit for
    bit. cooler reads every chunk from disk at every pass: on a 10 kb map with tens of millions of pixels and hundreds
    of passes that took most of an hour. When _FIT_THREADS > 1, chunks are evaluated across a thread pool and
    reduced in chunk order, giving bit-identical weights with multi-core speed."""
    if int(clr.info['nnz']) > GENOME_FIT_MAX_PIXELS:
        return _STOCK_GENOME(bias, clr, spans, filters, chunksize, map, tol, max_iters, rescale_marginals, use_lock)
    from concurrent.futures import ThreadPoolExecutor
    from functools import reduce
    from operator import add
    n_bins = len(bias)
    chunks = []
    with clr.open('r') as grp:           # the chunks cooler's chunkgetter reads at every pass, read once
        bins = get(grp['bins'], as_dict=True)
        for a, b in spans:
            chunk = {'bins': bins, 'pixels': get(grp['pixels'], a, b, as_dict=True)}
            data = _ice._init(chunk)
            for f in filters:
                data = f(chunk, data)
            chunks.append((chunk, data))
    threads = min(max(1, int(_FIT_THREADS)), max(1, len(chunks)))

    def _one(cd):
        c, d = cd
        return _ice._marginalize(c, _ice._timesouterproduct(bias, c, d))

    executor = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
    try:
        for _ in range(max_iters):
            parts = executor.map(_one, chunks) if executor is not None else (_one(cd) for cd in chunks)
            marg = reduce(add, parts, np.zeros(n_bins))
            nzmarg = marg[marg != 0]
            if not len(nzmarg):
                scale = np.nan
                bias[:] = np.nan
                var = 0.0
                break
            marg = marg / nzmarg.mean()
            marg[marg == 0] = 1
            bias /= marg
            var = nzmarg.var()
            _ice.logger.info(f'variance is {var}')
            if var < tol:
                break
        else:
            import warnings
            warnings.warn('Iteration limit reached without convergence.', _ice.ConvergenceWarning)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    scale = nzmarg.mean()
    bias[bias == 0] = np.nan
    if rescale_marginals:
        bias /= np.sqrt(scale)
    return bias, scale, var


_STOCK_GENOME = _ice._balance_genomewide


class in_memory_fits:
    """cooler's genome-wide and cis-only fits swapped for _genome_fit and _cis_fit while a map is balanced (cooler
    0.9.3, the version both repeat); the stock fits are put back on exit."""

    def __init__(self, nproc=1):
        self.nproc = max(1, int(nproc))

    def __enter__(self):
        global _FIT_THREADS
        if cooler.__version__ != '0.9.3':
            raise RuntimeError(f'_split._genome_fit and _cis_fit repeat cooler 0.9.3\'s fits; this image has cooler '
                               f'{cooler.__version__}: check them against that version first')
        self.saved = _ice._balance_genomewide, _ice._balance_cisonly, _FIT_THREADS
        _ice._balance_genomewide, _ice._balance_cisonly = _genome_fit, _cis_fit
        _FIT_THREADS = self.nproc
        return self

    def __exit__(self, *exc):
        global _FIT_THREADS
        _ice._balance_genomewide, _ice._balance_cisonly, _FIT_THREADS = self.saved
        return False


class _in_memory_cis:
    """cooler's cis-only fit swapped for _cis_fit while the halves are balanced (the image's cooler is 0.9.3, the
    version _cis_fit repeats)."""

    def __init__(self, nproc=1):
        self.nproc = max(1, int(nproc))

    def __enter__(self):
        global _FIT_THREADS
        if cooler.__version__ != '0.9.3':
            raise RuntimeError(f'_split._cis_fit repeats cooler 0.9.3\'s cis-only fit; this image has cooler '
                               f'{cooler.__version__}: check it against that version first')
        self.saved = _ice._balance_cisonly, _FIT_THREADS
        _ice._balance_cisonly = _cis_fit
        _FIT_THREADS = self.nproc
        return self

    def __exit__(self, *exc):
        global _FIT_THREADS
        _ice._balance_cisonly, _FIT_THREADS = self.saved
        return False


def _balance_half(task):
    """Balance one cis-only half cooler in memory (_in_memory_cis) and return its per-chromosome converged flags."""
    path, max_iters, kw = task
    with _in_memory_cis():
        stats = balance_copy(cooler.Cooler(str(path)), 1, 'weight', max_iters=int(max_iters), **kw)
    return np.asarray(stats['converged']).tolist() if isinstance(stats, dict) else None


def halves(clr, chroms, seed, folder, weight='weight', max_iters=2000, nproc=1):
    """The two halves of `clr` written under `folder` (half1.cool, half2.cool) and each balanced cis-only into `weight`
    with the filter and convergence settings recorded on the source weight column (as _maps.balance_like, with
    `nproc` workers): map_halves and compartment_split_half. Returns ([path1, path2], {chrom: {source, half1, half2}}
    cis contacts, {half: converged flags}, balance settings). Refused for a map with no `weight` column (stored
    normalized values cannot be split into read halves)."""
    if str(weight).upper() == 'NONE' or weight not in clr.bins().columns:
        raise ValueError(f'the halves split read counts and balance each half like the source weight; the map has no '
                         f'{weight!r} column (weight NONE reads stored values, which cannot be split into read halves)')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / 'half1.cool', folder / 'half2.cool']
    counts = split_cis(clr, chroms, int(seed), *paths)
    attrs = weight_attrs(clr, weight)
    kw = {k: attrs[k] for k in BALANCE_KEYS if k in attrs and attrs[k] is not None}
    kw['cis_only'] = True
    kw.pop('trans_only', None)
    tasks = [(str(path), int(max_iters), kw) for path in paths]
    if int(nproc) >= 2:
        import multiprocess
        with multiprocess.get_context('spawn').Pool(2) as pool:
            flags = pool.map(_balance_half, tasks, chunksize=1)
    else:
        flags = [_balance_half(task) for task in tasks]
    converged = {i: flag for i, flag in enumerate(flags, 1)}
    return [str(p) for p in paths], counts, converged, kw


def sign_agreement(e1_a, e1_b):
    """Share of bins with a value in both halves whose E1 signs agree (0 counted as no sign); and the bins compared."""
    a, b = np.asarray(e1_a, float), np.asarray(e1_b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    n = int(ok.sum())
    return (float(np.mean(np.sign(a[ok]) == np.sign(b[ok]))) if n else float('nan')), n

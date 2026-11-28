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

Used by compartment_eigenvector and compartment_strength (split_half) and by the compartment_comparison query; built
to serve any reading that needs a discover-on-one-half, read-on-the-other check."""
from pathlib import Path

import cooler
import numpy as np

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


def split_balanced(clr, chroms, seed, folder, weight='weight', max_iters=2000, nproc=1):
    """The two halves of `clr` written under `folder` (half1.cool, half2.cool) and each balanced cis-only into `weight`
    with the filter and convergence settings recorded on the source weight column (as _maps.balance_like, with
    `nproc` workers). Returns ([path1, path2], counts, {half: converged flags}, balance settings)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / 'half1.cool', folder / 'half2.cool']
    counts = split_cis(clr, chroms, seed, *paths)
    attrs = weight_attrs(clr, weight) if weight in clr.bins().columns else {}
    kw = {k: attrs[k] for k in BALANCE_KEYS if k in attrs and attrs[k] is not None}
    kw['cis_only'] = True
    kw.pop('trans_only', None)
    converged = {}
    for i, path in enumerate(paths, 1):
        stats = balance_copy(cooler.Cooler(str(path)), int(nproc), 'weight', max_iters=int(max_iters), **kw)
        converged[i] = np.asarray(stats['converged']).tolist() if isinstance(stats, dict) else None
    return [str(p) for p in paths], counts, converged, kw


def sign_agreement(e1_a, e1_b):
    """Share of bins with a value in both halves whose E1 signs agree (0 counted as no sign); and the bins compared."""
    a, b = np.asarray(e1_a, float), np.asarray(e1_b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    n = int(ok.sum())
    return (float(np.mean(np.sign(a[ok]) == np.sign(b[ok]))) if n else float('nan')), n

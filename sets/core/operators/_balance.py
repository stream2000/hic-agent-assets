"""Balancing of a cooler with explicit parameters (cooler.balance_cooler on a resident pixel table), and the settings a
balanced matrix records on its weight column. Used by rebalance_matrix and split_half; merge_replicates only merges."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context

import cooler
import numpy as np
from threadpoolctl import threadpool_limits

from . import _chromnames

BALANCE = ['cis_only', 'trans_only', 'ignore_diags', 'mad_max', 'min_nnz', 'min_count',
           'tol', 'max_iters', 'rescale_marginals']
# Filter and convergence settings a balanced matrix records on its weight column. Balancing a
# derived matrix (a pool of replicates, a depth draw) "like" its sources reuses these;
# max_iters stays explicit (the cap).
INHERITED = ('mad_max', 'ignore_diags', 'min_nnz', 'min_count', 'tol')
# What contacts the balance keeps. A pool of replicates balances on the same contacts as the replicates did, so
# the merged map and the replicates are normalised alike; a depth draw (rebalance_matrix) keeps its own cis_only
# because a cis-drawn matrix has no trans to balance on.
POOL_INHERITED = ('cis_only', 'trans_only') + INHERITED


def balance_like(params, like, keys=INHERITED):
    """Params with the settings (`keys`) recorded on the `like` matrices' weight column; they must agree.
    A source whose record lacks a setting says nothing about it: if no source records it, the explicit param stays."""
    if not like:
        return params, {}
    # A source without recorded settings for this column contributes none (explicit params stay).
    recorded = [obj.facts.get('weights', {}).get(params['weight'], {}) for obj in like]
    inherited = {}
    for key in keys:
        values = {r[key] for r in recorded if key in r}
        if len(values) > 1:
            each = ', '.join(f"{obj.facts.get('sample') or obj.object_id}: {r[key]}"
                             for obj, r in zip(like, recorded) if key in r)
            raise ValueError(f'like matrices record different {key} on {params["weight"]!r} ({each})')
        if values:
            inherited[key] = values.pop()
    return dict(params, **inherited), inherited


class _MemoryCooler:
    """Read-only Cooler tables for the unchanged cooler.balance_cooler pipeline.

    cooler.core.get accepts dictionaries of arrays as well as HDF5 groups. Keep
    pixel positions intact so both preprocessing and chromosome-local iteration
    retain Cooler's exact chunk boundaries and floating-point reduction order.
    """

    def __init__(self, clr, cis_only):
        self.info = clr.info
        self._chroms = clr.chroms()[:]
        with clr.open('r') as group:
            self._indexes = {name: group['indexes'][name][:]
                             for name in ('chrom_offset', 'bin1_offset')}
            bins = {'chrom': group['bins']['chrom'][:]}
            pixels = {}
            for name in ('bin1_id', 'bin2_id', 'count'):
                source = group['pixels'][name]
                if cis_only:
                    values = np.empty(source.shape, dtype=source.dtype)
                    offsets = self._indexes['bin1_offset'][self._indexes['chrom_offset']]
                    for lo, hi in zip(offsets[:-1], offsets[1:]):
                        values[lo:hi] = source[lo:hi]
                else:
                    values = source[:]
                pixels[name] = values
        self._tables = {'bins': bins, 'pixels': pixels}

    def open(self, mode='r'):
        return nullcontext(self._tables)

    def chroms(self):
        return self._chroms

    def _load_dset(self, name):
        return self._indexes[name.removeprefix('indexes/')]


_worker_cooler = None


def _set_worker_cooler(resident):
    global _worker_cooler
    _worker_cooler = resident


def _get_worker_cooler():
    return _worker_cooler


class _SharedCooler(_MemoryCooler):
    def __reduce__(self):
        # Cooler sends the chunk getter with each task. Send a reference to the
        # read-only tables inherited by the forked worker, not the arrays.
        return _get_worker_cooler, ()


def balance_chromosomes(clr, chroms):
    """Chromosomes in scope, in the cooler's order and spelling. An empty scope uses every chromosome."""
    sizes = {str(c): int(n) for c, n in clr.chromsizes.items()}
    wanted = set(_chromnames.spell([str(chrom) for chrom in chroms], sizes)) if chroms else sizes
    return [chrom for chrom in clr.chromnames if chrom in wanted]


def balance_in_memory(clr, params, nproc, *, chroms=None):
    """Same Cooler algorithm, parameters and chunks; resident pixel source."""
    kwargs = {key: params[key] for key in BALANCE}
    kwargs['chunksize'] = params['chunksize']
    # Cooler 0.9.3 dispatches the raw marginal pass (plus one for min_nnz),
    # then one map call per ICE iteration. Cis passes start at the chromosome's
    # first pixel. Count dispatches without changing worker inputs or order.
    filtering_passes = 1 + int(params['min_nnz'] > 0)
    iterations = Counter()
    dispatches = 0

    def count_iterations(dispatch):
        def run(pipeline, spans):
            nonlocal dispatches
            if dispatches >= filtering_passes and spans:
                iterations[spans[0][0] if params['cis_only'] else 0] += 1
            dispatches += 1
            return dispatch(pipeline, spans)
        return run

    with threadpool_limits(limits=1):
        if nproc == 1:
            resident = _MemoryCooler(clr, params['cis_only'])
            weights, stats = cooler.balance_cooler(resident, **kwargs, map=count_iterations(map))
        else:
            # The constructor closes the HDF5 file before forking. The ordered
            # map preserves Cooler's floating-point reduction order.
            resident = _SharedCooler(clr, params['cis_only'])
            with ProcessPoolExecutor(max_workers=nproc, mp_context=get_context('fork'),
                                     initializer=_set_worker_cooler, initargs=(resident,)) as pool:
                weights, stats = cooler.balance_cooler(resident, **kwargs, map=count_iterations(pool.map))
    if params['cis_only']:
        offsets = resident._load_dset('indexes/bin1_offset')[resident._load_dset('indexes/chrom_offset')]
        counts = [iterations[lo] if lo != hi else 0 for lo, hi in zip(offsets[:-1], offsets[1:])]
    else:
        counts = [iterations[0]]
    if chroms:
        analysed = set(balance_chromosomes(clr, chroms))
        for chrom in clr.chromnames:
            if chrom not in analysed:
                weights[slice(*clr.extent(chrom))] = np.nan
    # Identical dataset encoding and attributes to cooler.balance_cooler(store=True).
    with clr.open('r+') as group:
        name = params['weight']
        if name in group['bins']:
            del group['bins'][name]
        dataset = group['bins'].create_dataset(
            name, data=weights, compression='gzip', compression_opts=6)
        dataset.attrs.update(stats)
    return weights, dict(stats, n_iterations=counts)


def balance_records(regions, converged, stats, analysed):
    return [dict(chrom=chrom, converged=bool(ok), n_iterations=int(count))
            for chrom, ok, count, included in zip(regions, converged, stats['n_iterations'], analysed) if included]

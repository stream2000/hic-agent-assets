"""Pool the selected raw matrix layers and balance once with explicit parameters."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context

import cooler
import h5py
import numpy as np
from threadpoolctl import threadpool_limits
from ._common import content_facts, output, write_json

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


def blank_creation_date(path):
    """cooler stamps every file it writes with the wall-clock time (creation-date); blank it in
    place so the same content gives the same bytes, and so the same object id. Deleting the
    attribute instead leaves the old timestamp bytes in the file."""
    with h5py.File(path, 'r+') as f:
        f.attrs.modify('creation-date', '')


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


def balance_in_memory(clr, params, nproc):
    """Same Cooler algorithm, parameters and chunks; resident pixel source."""
    kwargs = {key: params[key] for key in BALANCE}
    kwargs['chunksize'] = params['chunksize']
    with threadpool_limits(limits=1):
        if nproc == 1:
            resident = _MemoryCooler(clr, params['cis_only'])
            weights, stats = cooler.balance_cooler(resident, **kwargs)
        else:
            # The constructor closes the HDF5 file before forking. The ordered
            # map preserves Cooler's floating-point reduction order.
            resident = _SharedCooler(clr, params['cis_only'])
            with ProcessPoolExecutor(max_workers=nproc, mp_context=get_context('fork'),
                                     initializer=_set_worker_cooler, initargs=(resident,)) as pool:
                weights, stats = cooler.balance_cooler(resident, **kwargs, map=pool.map)
    # Identical dataset encoding and attributes to cooler.balance_cooler(store=True).
    with clr.open('r+') as group:
        name = params['weight']
        if name in group['bins']:
            del group['bins'][name]
        dataset = group['bins'].create_dataset(
            name, data=weights, compression='gzip', compression_opts=6)
        dataset.attrs.update(stats)
    return weights, stats


def run(ctx, inputs, params):
    matrices = inputs['matrices']
    path = ctx.staging / 'merged.cool'
    ctx.staging.mkdir(parents=True, exist_ok=True)
    members = [s for obj in matrices for s in obj.facts.get('members', [obj.facts['sample']])]
    condition = params.get('condition') or matrices[0].facts['condition']
    facts = {'sample': params.get('sample') or f'merged_{condition}', 'condition': condition, 'members': members,
             'source_matrices': [obj.object_id for obj in matrices]}
    cooler.merge_coolers(str(path), [obj.uri for obj in matrices], params['chunksize'],
                         columns=['count'], dtypes={'count': 'int64'}, metadata=content_facts(facts))
    blank_creation_date(path)
    clr = cooler.Cooler(str(path))
    params, inherited = balance_like(params, inputs.get('like') or [], POOL_INHERITED)
    if params['rebalance']:
        weights, stats = balance_in_memory(clr, params, ctx.nproc)
        # A balance with no finite weight is a failure; one that did not converge keeps its final weights, as cooler's
        # default --convergence-policy store_final does and cooltools reads them (D114, as rebalance_matrix).
        if not np.isfinite(weights).any():
            raise ValueError('merged matrix balancing yielded no finite weights')
        converged = np.atleast_1d(stats['converged']).astype(bool)
        regions = list(clr.chromnames) if params['cis_only'] else ['ALL']
        failed = [r for r, ok in zip(regions, converged) if not ok]
    facts['binning'] = {'bin_size': int(clr.binsize)}
    facts['reference'] = matrices[0].facts['reference']
    facts['balance_parameters'] = {key: params[key] for key in BALANCE}
    if params['rebalance']:
        # Same shape as registered matrices' weight attributes, so consumers' checks can compare.
        # converged: true when every region converged; otherwise as cooler stores it, one flag per chromosome under
        # cis_only (read by dataset.unconverged_notes) and one for the genome otherwise
        facts['weights'] = {params['weight']: dict(facts['balance_parameters'], converged=True if not failed else
                                                   [bool(c) for c in converged] if params['cis_only'] else False)}
    if inherited:
        facts['balance_like'] = {'matrices': [o.object_id for o in inputs['like']], 'inherited': inherited}
    write_json(ctx, 'merge.json', dict(facts, sum=int(clr.info['sum'])))
    settings = {'cooler.merge_coolers dtypes': {'count': 'int64'}}
    stats = {'n_members': len(members), 'sum': int(clr.info['sum']), 'settings': settings}
    # sample/condition left null take the merged label and the first matrix's condition.
    effective = {key: facts[key] for key in ('sample', 'condition') if not params.get(key)}
    if params['rebalance']:
        settings['cooler.balance_cooler parameters used'] = facts['balance_parameters']
        if inherited:
            settings['cooler.balance_cooler parameters inherited'] = inherited
            effective.update(inherited)
    if effective:
        stats['effective_params'] = effective
    if params['rebalance'] and failed:
        stats['data_notes'] = [
            f"balance did not converge after {params['max_iters']} iterations for {facts['sample']} (pooled "
            f"{', '.join(members)}) on " + ('the whole genome' if failed == ['ALL'] else ', '.join(failed))
            + f" ({int(clr.info['sum'])} contacts, {int(clr.binsize)} bp bins); the run uses the final weights, as "
            "cooler (--convergence-policy store_final) and cooltools do, so read its results with that in mind"]
    if not params['rebalance']:
        stats['unused_params'] = {key: 'rebalance=false: this step only merges raw counts and does not balance; balancing is in the rebalancing step that follows'
                                  for key in [*BALANCE, 'weight']}
    return output('matrix', path, facts=facts, stats=stats)

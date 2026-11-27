"""Runs inside the registered custardpy-3.6.1 image (cooler 0.9.3; called by hic_to_cooler): `cooler balance` with an
ordered parallel map, so the weights it writes are the same bits on every run and at any number of processes.

`cooler balance -p N` maps the chunks with `multiprocess.Pool.imap_unordered` and folds the per-chunk marginals with
`.reduce(add, ...)` in the order they come back, so the floating-point sum order follows process timing and the weights
differ in the last bits from run to run (4 ulp, measured on a 100 kb map). This script calls the same function the
command calls (cooler.balance_cooler, the command's own `ice.iterative_correction` alias) with the command's defaults,
writes the same `weight` column and attributes (`store=True`), and only changes the map: `Pool.imap` returns the chunks
in submission order, so the sum is `-p 1`'s, bit for bit, while the chunks are still spread over N processes.

Usage: balance_ordered.py <cooler> [<processes>]. Not imported by the engine."""
import sys

import cooler

# cooler balance's own defaults (cooler 0.9.3 cli/balance.py): genome-wide, mad-max 5, min-nnz 10, min-count 0,
# ignore-diags 2, tol 1e-5, 200 iterations, 10e6 pixels per chunk, rescale_marginals; store_final (the weights are
# stored whether or not the iteration converged: the `converged` attribute says which)
DEFAULTS = dict(cis_only=False, trans_only=False, ignore_diags=2, mad_max=5, min_nnz=10, min_count=0,
                tol=1e-5, rescale_marginals=True, use_lock=False)
CHUNKSIZE = 10_000_000
# library choice [A357]
MAX_ITERS = 200


def balance(path, nproc=1, *, max_iters=MAX_ITERS, chunksize=CHUNKSIZE):
    """Balance the cooler at `path` into bins/weight with `nproc` processes; returns (weights, stats)."""
    clr = cooler.Cooler(path)
    kwargs = dict(DEFAULTS, max_iters=max_iters, chunksize=chunksize, store=True, store_name='weight')
    if nproc <= 1:
        return cooler.balance_cooler(clr, map=map, **kwargs)
    from multiprocess import Pool   # the pool the command uses (cooler's chunk functions are closures)
    pool = Pool(nproc)
    try:
        return cooler.balance_cooler(clr, map=pool.imap, **kwargs)
    finally:
        pool.close()
        pool.join()


if __name__ == '__main__':
    balance(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)

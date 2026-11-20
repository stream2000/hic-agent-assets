"""Split one sample's raw contacts into two complementary random halves (split-half pseudoreplicates) and balance
the half asked for the way the source matrix's weight column records.

Each pixel's count n is split as k ~ Binomial(n, 1/2) into half 1 and n - k into half 2 (binomial thinning of
counts: for Poisson counts the two halves are independent, each with half the mean; Neufeld, Dharamshi, Gao & Witten
2024 JMLR 25:57 "Data thinning for convolution-closed distributions"; the pseudoreplicates of the ENCODE pipelines,
which split one replicate's reads at random into two halves to read its own reproducibility, Landt et al. 2012
Genome Res 22:1813). The draw is fixed by (seed, chunk start), so half 1 and half 2 are two steps that make the same
draw and keep complementary parts; every contact is in exactly one half. Cis and trans are both split.

The halves have half the depth: their difference is the sample's counting noise at half depth (larger than at full
depth), and it does not see the variation between biological replicates; pair_contrast reads it as the noise ruler
of a condition with a single sample, and the evidence stays weak. The whole interface (when it is used, which
difference is the ruler, what the card says, how a family joins) is in pair_contrast's docstring."""
import cooler
import h5py
import numpy as np

from ._common import HALF, one, output, write_json
from ._limits import DataUnavailable
from .merge_replicates import BALANCE, balance_in_memory, balance_like


def blank_creation_date(path):
    """Same content, same bytes, same object id (as downsample_matrix)."""
    with h5py.File(path, 'r+') as f:
        f.attrs.modify('creation-date', '')


def thinned(clr, half, seed, chunksize):
    """The pixels of one half, chunk by chunk; the binomial draw of a chunk is fixed by (seed, chunk start)."""
    for lo in range(0, int(clr.info['nnz']), chunksize):
        pixels = clr.pixels()[lo:lo + chunksize][['bin1_id', 'bin2_id', 'count']]
        counts = pixels['count'].to_numpy().astype(np.int64)
        kept = np.random.default_rng([seed, lo]).binomial(counts, 0.5)
        pixels['count'] = kept if half == 1 else counts - kept
        yield pixels.loc[pixels['count'] > 0]


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    half, seed = int(params['half']), int(params['seed'])
    if half not in (1, 2):
        raise ValueError('half must be 1 or 2')
    clr = cooler.Cooler(obj.uri)
    ctx.staging.mkdir(parents=True, exist_ok=True)
    path = ctx.staging / 'half.cool'
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    cooler.create_cooler(str(path), bins, thinned(clr, half, seed, params['chunksize']), ordered=True,
                         dtypes={'count': 'int64'})
    blank_creation_date(path)
    out = cooler.Cooler(str(path))
    # balanced like the source: the filter and convergence settings its weight column records
    balance, inherited = balance_like({k: params[k] for k in [*BALANCE, 'weight', 'chunksize']}, [obj])
    weights, stats = balance_in_memory(out, balance, ctx.nproc)
    regions = list(out.chromnames) if balance['cis_only'] else ['ALL']
    converged = np.atleast_1d(stats['converged']).astype(bool)
    failed = [r for r, ok in zip(regions, converged) if not ok]
    name = f"{obj.facts['sample']}{HALF}{half}"
    if failed or not np.isfinite(weights).any():
        raise DataUnavailable(f"{name} ({int(out.info['sum'])} contacts, {int(out.binsize)} bp bins) cannot be "
                              f"balanced: {', '.join(failed) or 'every bin'} did not converge in "
                              f"{balance['max_iters']} iterations or was filtered out")
    split = dict(source_sample=obj.facts['sample'], source_matrix=obj.object_id, half=half, seed=seed,
                 method='binomial thinning p=0.5 per pixel, numpy default_rng((seed, chunk start)); half 2 = n - half 1',
                 chunksize=params['chunksize'], source_contacts=int(clr.info['sum']), contacts=int(out.info['sum']))
    facts = {key: obj.facts[key] for key in ('condition', 'reference', 'binning') if key in obj.facts}
    facts.update(sample=name, members=[name], source_matrices=[obj.object_id], split=split,
                 balance_parameters={key: balance[key] for key in BALANCE},
                 weights={balance['weight']: dict({key: balance[key] for key in BALANCE}, converged=True)})
    if inherited:
        facts['balance_like'] = {'matrices': [obj.object_id], 'inherited': inherited}
    write_json(ctx, 'split.json', split)
    settings = {'cooler.balance_cooler parameters used': facts['balance_parameters']}
    if inherited:
        settings['cooler.balance_cooler parameters inherited'] = inherited
    return output('matrix', path, facts=facts,
                  stats={'sum': split['contacts'], 'source_sum': split['source_contacts'], 'settings': settings,
                         **({'effective_params': inherited} if inherited else {})})

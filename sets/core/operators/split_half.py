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
from ._balance import BALANCE, balance_chromosomes, balance_in_memory, balance_like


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


def source_balance(obj, clr, params):
    """Use the selected weight's recorded settings, including the Cooler file's bin-column attributes."""
    balance, inherited = balance_like({k: params[k] for k in [*BALANCE, 'weight', 'chunksize']}, [obj], BALANCE)
    with clr.open('r') as group:
        column = group['bins'].get(params['weight'])
        if column is not None:
            for key in BALANCE:
                if key not in inherited and key in column.attrs:
                    inherited[key] = column.attrs[key].item()
    if inherited.get('cis_only'):
        inherited.setdefault('trans_only', False)
    if inherited.get('trans_only'):
        inherited.setdefault('cis_only', False)
    balance.update(inherited)
    return balance, inherited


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
    balance, inherited = source_balance(obj, clr, params)
    scope = params.get('chroms')
    weights, stats = balance_in_memory(out, balance, ctx.nproc, chroms=scope)
    chroms = balance_chromosomes(out, scope)
    regions = list(out.chromnames) if balance['cis_only'] else ['ALL']
    converged = np.atleast_1d(stats['converged']).astype(bool)
    failed = [r for r, ok in zip(regions, converged) if not ok and (r == 'ALL' or r in chroms)]
    empty = []
    if scope:
        # A chromosome without usable full-map weights cannot contribute to its half-depth ruler.
        source_weights = clr.bins()[:].get(balance['weight'])
        empty = [c for c in chroms if not np.isfinite(weights[slice(*out.extent(c))]).any()
                 and (source_weights is None or np.isfinite(source_weights.iloc[slice(*clr.extent(c))]).any())]
    name = f"{obj.facts['sample']}{HALF}{half}"
    contacts = int(out.info['sum'])
    bin_size = int(out.binsize)
    resolution = f'{bin_size / 1000:g} kb' if bin_size >= 1000 else f'{bin_size} bp'
    if empty or not np.isfinite(weights).any():
        raise DataUnavailable(f"Split-half ruler not available: {name} has no usable weights at {resolution} on "
                              f"{', '.join(empty) or 'any chromosome'} ({contacts:,} contacts per half).")
    if failed:
        where = 'the whole genome' if failed == ['ALL'] else ', '.join(failed)
        raise DataUnavailable(f"Split-half ruler not available: halves did not converge at {resolution} "
                              f"({name}: {contacts:,} contacts per half, after {balance['max_iters']:,} ICE iterations on {where}).")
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

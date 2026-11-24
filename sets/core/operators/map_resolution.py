"""Standard verb: the map resolution of each sample's cooler/mcool (Rao et al. 2014).

Rao et al. 2014 (Cell, Results "In situ Hi-C methodology and maps"): "map resolution [is] the smallest locus size such
that 80% of loci have at least 1000 contacts". Juicer's own script (misc/calculate_map_resolution.sh, in the CustardPy
image) counts, for every bin of the genome, the read ends that fall in it (a contact counts once in the bin of each of
its two ends, cis and trans), and calls a bin size passing when the bins with >= 1000 such counts are at least 80 % of
genome size / bin size.

On a contact matrix the finest locus is the matrix's bin, so the search runs over the bin sizes the file stores (every
resolution of an mcool, the one of a cool), coarse to fine: each bin's count is cooltools.coverage on raw counts with
no diagonal dropped (each pixel counted at both of its bins, the main diagonal twice: the per-read-end count of the
Juicer script), the denominator the bins of the analysed chromosomes. The map resolution is the smallest stored bin size
that passes, an upper bound of the paper's number (which searches 50 bp steps on the read pairs). The search stops at
the first stored bin size that fails (finer ones have fewer contacts per bin)."""
import cooler
import numpy as np
import pandas as pd
from cooltools.api.coverage import coverage

from ._chromnames import key as chrom_key
from ._common import output, write_table

COLUMNS = ['sample', 'condition', 'bin_size', 'n_bins', 'n_bins_enough', 'fraction_enough', 'passes', 'map_resolution',
           'min_contacts', 'min_fraction', 'median_contacts', 'n_chroms', 'not_evaluable']


def size_text(bin_size):
    """20000 -> '20 kb', 1000000 -> '1 Mb' (a bin size as the card says it)."""
    n = int(bin_size)
    return f'{n / 1e6:g} Mb' if n % 1_000_000 == 0 else f'{n / 1e3:g} kb' if n % 1000 == 0 else f'{n} bp'


def unresolved(row):
    """Why a sample has no map resolution: no stored bin size passes. The search starts at the coarsest bin size the input
    holds, so one failing row is that size, and a map resolution coarser than it would need a coarser input (a per-resolution
    .cool holds the one size it was bound at)."""
    return (f"cannot be estimated from this input: the coarsest bin size it holds, {size_text(row['bin_size'])}, has "
            f"{row['fraction_enough']:.1%} of bins with at least {row['min_contacts']:g} contacts (needs {row['min_fraction']:.0%}); "
            'the map resolution is coarser than that')


def search(sample, condition, levels, params):
    """[rows]: levels = [(bin size, per-bin count array of the analysed bins)] in any order; coarse to fine, stop
    after the first failing level. map_resolution on every row: the smallest passing bin size (NaN when none)."""
    need, share = float(params['min_contacts']), float(params['min_fraction'])
    rows = []
    for bin_size, counts in sorted(levels, key=lambda x: -x[0]):
        enough = int(np.sum(counts >= need))
        fraction = enough / len(counts) if len(counts) else float('nan')
        rows.append(dict(sample=sample, condition=condition, bin_size=int(bin_size), n_bins=int(len(counts)),
                         n_bins_enough=enough, fraction_enough=fraction, passes=bool(fraction >= share),
                         min_contacts=need, min_fraction=share,
                         median_contacts=float(np.median(counts)) if len(counts) else float('nan')))
        if not rows[-1]['passes']:
            break
    passing = [r['bin_size'] for r in rows if r['passes']]
    best = float(min(passing)) if passing else float('nan')
    for r in rows:
        r['map_resolution'] = best
        r['not_evaluable'] = '' if passing else unresolved(r)
    return rows


def cooler_levels(path, uri, chroms):
    """[(bin size, counts of the analysed bins)] for every resolution the file stores (one for a .cool)."""
    groups = [g for g in cooler.fileops.list_coolers(str(path)) if g.startswith('/resolutions/')]
    uris = [f'{path}::{g}' for g in groups] if groups else [uri]
    levels, n_chroms = [], 0
    for one in uris:
        clr = cooler.Cooler(one)
        _, total = coverage(clr, ignore_diags=0, clr_weight_name=None)
        bins = clr.bins()[['chrom']][:]
        bare = {chrom_key(c) for c in chroms}   # the analysed chromosomes, with or without chr
        keep = (bins.chrom.astype(str).map(chrom_key).isin(bare).to_numpy() if chroms
                else np.ones(len(bins), dtype=bool))
        n_chroms = int(bins.chrom[keep].nunique())
        levels.append((int(clr.binsize), np.asarray(total)[keep]))
    return levels, n_chroms


def run(ctx, inputs, params):
    chroms = [str(c) for c in params.get('chroms') or []]
    rows = []
    for obj in inputs['matrix']:
        levels, n_chroms = cooler_levels(obj.path, obj.uri, chroms)
        found = search(obj.facts['sample'], obj.facts.get('condition'), levels, params)
        rows += [dict(r, n_chroms=n_chroms) for r in found]
    frame = pd.DataFrame(rows, columns=COLUMNS)
    facts = {'quantity': 'map resolution (Rao et al. 2014): the smallest stored bin size at which at least min_fraction of '
                         'the bins have at least min_contacts contacts (read ends: cooltools coverage, raw, no diagonal dropped)',
             'chroms': chroms or 'all chromosomes of the file', 'format': 'cooler'}
    (ctx.staging / 'result/map_resolution').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, 'result/map_resolution/resolutions.parquet', frame, facts, tsv=True)
    return output('resolutions', path, facts=facts, stats={'n_samples': int(frame['sample'].nunique())})

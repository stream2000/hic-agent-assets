"""Matrix-grid approximation of Lieberman-Aiden et al. (2009), Fig. 2A."""
from itertools import combinations

import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._common import one, outputs, write_table
from .chromosome_pair_contacts import CHUNK, chromosome_counts, scope_of

FOLDER = 'result/cis_trans_probability'
COLUMNS = ['chrom', 'chrom_length_bp', 'distance_low_bp', 'distance_high_bp', 'distance_mid_bp',
           'cis_contacts', 'cis_possible_bp2', 'cis_probability', 'trans_max', 'trans_aggregate',
           'trans_min', 'trans_mean']


def cis_counts(clr, chrom, n_bins, width):
    """Sum each stored upper-triangle pixel once by the bin-start separation."""
    start, end = clr.extent(chrom)
    counts = np.zeros(n_bins, dtype=np.int64)
    with clr.open('r') as h5:
        first, last = map(int, h5['indexes/bin1_offset'][[start, end]])
        pixels = h5['pixels']
        for offset in range(first, last, CHUNK):
            chunk = slice(offset, min(offset + CHUNK, last))
            delta = pixels['bin2_id'][chunk] - pixels['bin1_id'][chunk]
            keep = (delta > 0) & (pixels['bin2_id'][chunk] < end)
            distances = delta[keep] * clr.binsize // width
            np.add.at(counts, distances, pixels['count'][chunk][keep].astype(np.int64))
    return counts


def run(ctx, inputs, params):
    matrix = one(inputs, 'matrices')
    clr = cooler.Cooler(matrix.uri)
    width = params['cis_distance_bin_width']
    if clr.binsize is None or width < clr.binsize:
        raise ValueError(f'cis_distance_bin_width={width} requires a fixed matrix bin size at most {width} bp (got {clr.binsize})')
    if clr.storage_mode != 'symmetric-upper':
        raise ValueError('cis-trans probability needs a symmetric-upper contact matrix')
    lengths = {chrom: int(length) for chrom, length in clr.chromsizes.items()}
    scope = scope_of(clr.chromnames, lengths, params['chroms'])
    if len(scope) < 2:
        raise ValueError('cis-trans probability needs at least two chromosomes in chroms')
    asked = params['cis_chroms']
    renamed = _chromnames.rename(asked, scope, lengths)
    focal = list(dict.fromkeys(renamed.get(chrom, chrom) for chrom in asked)) if asked else scope
    if missing := sorted(set(focal) - set(scope)):
        raise ValueError(f'cis_chroms must be in the selected chroms scope. Missing: {missing}')

    names, totals = chromosome_counts(clr)
    index = {chrom: i for i, chrom in enumerate(names)}
    rows = []
    for left, right in combinations(scope, 2):
        count = int(totals[index[left], index[right]])
        area = lengths[left] * lengths[right]
        rows.append((left, right, count, area, count / area))
    pairs = pd.DataFrame(rows, columns=['chrom1', 'chrom2', 'observed', 'possible_bp2', 'trans_probability'])
    trans_mean = pairs.trans_probability.mean()
    baselines, partners = {}, {}
    for chrom in scope:
        incident = pairs.loc[pairs.chrom1.eq(chrom) | pairs.chrom2.eq(chrom)]
        # The partner is named by the trans probability (contacts per bp^2), the quantity of Fig. 2A, never by O/E.
        other = incident.chrom1.where(incident.chrom2.eq(chrom), incident.chrom2).to_numpy()
        partners[chrom] = (other[int(np.argmax(incident.trans_probability.to_numpy()))],
                           other[int(np.argmin(incident.trans_probability.to_numpy()))])
        baselines[chrom] = (incident.trans_probability.max(),
                            sum(map(int, incident.observed)) / sum(map(int, incident.possible_bp2)),
                            incident.trans_probability.min(), trans_mean)

    curve = []
    for chrom in focal:
        start, end = clr.extent(chrom)
        n_bands = 1 + (end - start - 1) * clr.binsize // width
        counts = cis_counts(clr, chrom, n_bands, width)
        lows = np.arange(n_bands, dtype=np.int64) * width
        midpoints = lows + width / 2
        # The first band only has positive-offset support when it spans multiple grid bins.
        # The midpoint formula requires a positive span at the chromosome end.
        keep = (lows + width > clr.binsize) & (midpoints < lengths[chrom])
        for low, midpoint, count in zip(lows[keep], midpoints[keep], counts[keep]):
            area = (lengths[chrom] - midpoint) * width
            curve.append((chrom, lengths[chrom], low, low + width, midpoint, count, area, count / area,
                          *baselines[chrom]))

    frames = {
        'probabilities': pd.DataFrame(curve, columns=COLUMNS),
        'trans_pairs': pairs,
        'trans_baselines': pd.DataFrame([(chrom, *stats, *partners[chrom]) for chrom, stats in baselines.items()],
                                        columns=['chrom', 'trans_max', 'trans_aggregate', 'trans_min', 'trans_mean',
                                                 'trans_max_partner', 'trans_min_partner']),
    }
    paths = {}
    for name, frame in frames.items():
        frame.insert(0, 'sample', matrix.facts['sample'])
        frame.insert(1, 'condition', matrix.facts.get('condition'))
        paths[name] = write_table(ctx, f'{FOLDER}/{name}.parquet', frame, tsv=True)
    return outputs(paths, stats={'bin_size': clr.binsize, 'cis_rows': len(curve), 'trans_pairs': len(pairs)})

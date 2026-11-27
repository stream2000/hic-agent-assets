"""Read bounded hictkpy sparse row tiles and compute native reference DRF in the CustardPy image.

CustardPy makeMatrix_intra.sh dumps Juicer normalized cis pixels and expands them into a symmetric dense
TSV. The Q04 coding run read native pixels with hictkpy and used sparse inputs to the median filters.
Here every upper-triangle pixel still contributes to per-chromosome RPM, while only the band that can
reach a reported directional offset through the two median filters is kept in memory.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import cooler
import hictkpy
import numpy as np
from scipy import sparse

from _drf_tiles import drf_values, validate_range

READ_ROWS = 1024
TRACK_FIELDS = ("downstream", "upstream", "inside", "good", "totals")


def matrix_band(source, chrom, n, resolution, band, target):
    uri, fmt, normalization = source
    file = hictkpy.File(uri, resolution) if fmt == 'juicer_hic' else hictkpy.File(uri)
    bins = file.bins()
    length = file.chromosomes()[chrom]
    offset = bins.get(chrom, 0).id
    good = np.ones(n, dtype=bool)
    weights = None
    if fmt == 'juicer_hic' and normalization != 'NONE':
        weights = file.weights(normalization)[offset:offset+n]
    elif fmt == 'cooler' and normalization:
        weights = cooler.Cooler(uri).bins().fetch(chrom)[normalization].to_numpy()
        good = np.isfinite(weights)
        if normalization in {'KR', 'VC', 'VC_SQRT'}:
            with np.errstate(divide='ignore'):
                weights = 1 / weights

    total = 0.0
    rows, cols, values = [], [], []
    for start in range(0, n, READ_ROWS):
        stop = min(start + READ_ROWS, n)
        row_range = f'{chrom}:{start*resolution}-{min(stop*resolution, length)}'
        col_range = f'{chrom}:{start*resolution}-{length}'
        pixels = file.fetch(row_range, col_range, normalization='NONE', count_type='float64').to_coo()
        row, col, counts = pixels.row + start, pixels.col + start, pixels.data
        if weights is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                scale = weights[row] * weights[col]
                counts = counts / scale if fmt == 'juicer_hic' else scale * counts
            if fmt == 'juicer_hic':
                # Juicer Tools prints a float per normalized pixel. Undefined vector entries are absent
                # in the dump and the converter fills those positions with zero.
                counts = np.where(np.isfinite(counts), counts, 0).astype(np.float32).astype(float)
        if np.any(np.isinf(counts)) or np.any(counts < 0):
            raise ValueError('DRF requires nonnegative finite counts (NaN pixels are handled explicitly)')
        counts = np.nan_to_num(counts, nan=0)
        diagonal = row == col
        total += float(counts.sum() + counts[~diagonal].sum())
        keep = (col-row <= band) & (counts != 0)
        rows.append(row[keep])
        cols.append(col[keep])
        values.append(counts[keep])

    if not total > 0:
        raise ValueError(f'{chrom} has no positive cis contact sum for RPM normalization')
    row, col = np.concatenate(rows), np.concatenate(cols)
    data = np.concatenate(values) * (target / total)
    off_diagonal = row != col
    matrix = sparse.csr_matrix((np.concatenate((data, data[off_diagonal])),
                               (np.concatenate((row, col[off_diagonal])),
                                np.concatenate((col, row[off_diagonal])))), shape=(n, n))
    return matrix, good, total


def chromosome(pair, *, sample, reference, resolution, drf_range, median_size, chunk_bins, target):
    sample_chrom, reference_chrom, n = pair
    _, last = validate_range(resolution, drf_range, median_size)
    band = last + 4 * (median_size // 2)
    mat, good, total = matrix_band(sample, sample_chrom, n, resolution, band, target)
    ref, ref_good, ref_total = matrix_band(reference, reference_chrom, n, resolution, band, target)
    down, up, inside = drf_values(mat, ref, resolution, drf_range, median_size, chunk_bins)
    return down, up, inside, good & ref_good, np.array([total, ref_total])


def main(request_path, result_path):
    request = json.loads(Path(request_path).read_text())
    pairs, cores = request.pop('pairs'), request.pop('cores')
    calculate = partial(chromosome, **request)
    workers = min(cores, len(pairs))
    if workers > 1:
        # hictkpy's logger does not support fork.
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
            tracks = list(pool.map(calculate, pairs))
    else:
        tracks = list(map(calculate, pairs))
    payload = {f'{i}_{field}': value for i, track in enumerate(tracks)
               for field, value in zip(TRACK_FIELDS, track)}
    np.savez(result_path, **payload)


if __name__ == '__main__':
    main(*sys.argv[1:])

"""Compare DLR and ICF against HOMER 4.11.1 analyzeHiC in the registered image.
# image: custardpy-3.6.1   (HOMER, the tool compared with, is in the full image only, not in its light substitute)

The same contacts become HOMER HiCsummary records. HOMER derives the genome span from the
tag coordinates. The cooler has declared chromosome sizes and retains its terminal bins.
Near-diagonal readings are checked separately by counting directly from the cooler pixels.
"""
import os
import subprocess
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, SET, job, parameters, result_table

root = Path(sys.argv[1])
uri = str(SET / 'tests/data/dlr/map.cool')
clr = cooler.Cooler(uri)
bins = clr.bins()[:]
distal_distance, near_distance = 10 * BIN, 3 * BIN

raw_pixels = clr.pixels()[:]
tag_pixels = clr.pixels(join=True)[:]
env = {**os.environ, 'PATH': '/opt/HOMER/bin:' + os.environ['PATH']}
coords = ['chrom', 'start']


def homer_tags(scale):
    """Use 1-based tag positions. Put one end at each declared chromosome length so HOMER sees the same span."""
    tag_file = root / f'contacts-{scale}.hicsummary'
    tags = root / f'tags-{scale}'
    sizes = (clr.chromsizes * scale).to_dict()
    placed = set()
    with tag_file.open('w') as handle:
        for pixel in tag_pixels.itertuples(index=False):
            for k in range(pixel.count):
                ends = []
                for chrom, start, offset in ((pixel.chrom1, pixel.start1, 37 * k % 997),
                                             (pixel.chrom2, pixel.start2, (53 * k + 11) % 997)):
                    position = start * scale + 1 + offset
                    if (start + BIN) * scale == sizes[chrom] and chrom not in placed:
                        position = sizes[chrom]
                        placed.add(chrom)
                    ends += [chrom, str(position)]
                handle.write(f'r\t{ends[0]}\t{ends[1]}\t0\t{ends[2]}\t{ends[3]}\t1\n')
    assert placed == set(sizes)
    subprocess.run(['makeTagDirectory', str(tags), '-format', 'HiCsummary', str(tag_file)],
                         check=True, env=env, cwd=root, capture_output=True, text=True)
    return tags


def bands(layer, scale, normalized):
    """An independent dense end-by-end tally of the near and far bands."""
    axis = layer.bins()[:]
    matrix = layer.matrix(balance=False)[:].astype(float)
    matrix[np.diag_indices_from(matrix)] *= 2
    if normalized:
        cov = matrix.sum(axis=1)
        mean = cov.mean()
        good = (cov >= max(.5, .05 * mean)) & (cov <= mean + 8 * cov.std())
        patched = np.maximum(cov, .75 * mean)
        norm = 1e17 / (len(axis) * int(layer.binsize)) ** 2
        for i, row in enumerate(matrix):
            for j in np.flatnonzero(row):
                ci, cj = axis.chrom.iloc[i], axis.chrom.iloc[j]
                ri = cov[good & axis.chrom.eq(ci)].mean() / mean if good[i] else 0
                rj = cov[good & axis.chrom.eq(cj)].mean() / mean if good[j] else 0
                if ri * rj:
                    ref = norm * (ri * rj if ri * rj < .75 else 1)
                    row[j] *= ref / max(patched[i] * patched[j] / cov.sum(), ref / 100)
                else:
                    row[j] = 0
    cis = axis.chrom.to_numpy()[:, None] == axis.chrom.to_numpy()
    distance = np.abs(axis.start.to_numpy()[:, None] - axis.start.to_numpy())
    near = np.where(cis & (distance < near_distance * scale), matrix, 0).sum(axis=1)
    far = matrix.sum(axis=1) - near
    trans = np.where(~cis, matrix, 0).sum(axis=1)
    distal = np.where(cis & (distance >= distal_distance * scale), matrix, 0).sum(axis=1)
    local = np.where(cis & (distance >= near_distance * scale) & (distance < distal_distance * scale),
                     matrix, 0).sum(axis=1)
    return near, far, trans, distal, local


for scale, mode in ((1, 'raw'), (1, 'normalized'), (350, 'coverage-weighted')):
    layer = clr
    if scale != 1:
        stretched = bins.copy()
        stretched[['start', 'end']] *= scale
        cooler.create_cooler(str(root / 'stretched.cool'), stretched, raw_pixels, ordered=True)
        layer = cooler.Cooler(str(root / 'stretched.cool'))
    tags = homer_tags(scale) if mode != 'normalized' else root / 'tags-1'
    options = {'weight': 'NONE'} if mode == 'raw' else {}
    result = job(root / f'recipe-{mode}', 'distal_local_ratio.py', {'map': layer.uri},
                 parameters('distal_local_ratio', resolution=layer.binsize, chroms='all',
                            dlr_distance=distal_distance * scale, near_distance=near_distance * scale, **options))
    track = result_table(result, 'bins').set_index(coords)
    extra = ['-raw'] if mode == 'raw' else []
    run = subprocess.run(['analyzeHiC', str(tags), '-res', str(layer.binsize), '-window', str(layer.binsize),
                          '-dlrDistance', str(distal_distance * scale), '-nomatrix', '-compactionStats', mode, *extra],
                         check=True, env=env, cwd=root, capture_output=True, text=True)
    (root / f'homer-{mode}.log').write_text(run.stderr)
    terminal = set(layer.bins()[:].groupby('chrom', observed=True).tail(1)[coords].itertuples(index=False, name=None))
    for score, column in [('DLR', 'dlr'), ('ICF', 'icf'), ('COV', 'coverage')]:
        homer = pd.read_csv(root / f'{mode}.{score}.bedGraph', sep='\t', skiprows=1,
                            names=[*coords, 'end', 'value']).set_index(coords).value
        assert set(track.index) - set(homer.index) == terminal
        diff = (track.loc[homer.index, column] - homer).abs().max()
        print(f'{mode} {score}: {len(homer)} shared bins, maximum difference {diff:.3g}')
        np.testing.assert_allclose(track.loc[homer.index, column], homer, rtol=0, atol=5.1e-7)
    if mode == 'raw':
        raw_coverage = track.coverage.to_numpy()
    elif mode == 'coverage-weighted':
        multipliers = track.coverage.to_numpy() / raw_coverage
        assert np.ptp(multipliers) > 1, 'fixture has chromosome bins with distinct coverage multipliers'
    near, far, trans, distal, local = bands(layer, scale, mode != 'raw')
    for column, expected in (('near', near), ('coverage_without_near', far), ('icf_without_near', trans / far),
                             ('dlr_without_near', np.log2((distal + 1) / (local + 1)))):
        np.testing.assert_allclose(track[column], expected, atol=1e-12)
    np.testing.assert_allclose(result_table(result, 'summary').near_share.iloc[0], near.sum() / (near + far).sum())

# A span over 3.04 Gb would overflow a signed 64-bit square even with a small number of bins.
scale = 35_000
genome_span = bins.copy()
genome_span[['start', 'end']] *= scale
cooler.create_cooler(str(root / 'genome-span.cool'), genome_span, raw_pixels, ordered=True)
layer = cooler.Cooler(str(root / 'genome-span.cool'))
assert (len(genome_span) * int(layer.binsize)) ** 2 > np.iinfo(np.int64).max
result = job(root / 'recipe-genome-span', 'distal_local_ratio.py', {'map': layer.uri},
             parameters('distal_local_ratio', resolution=layer.binsize, chroms='all',
                        dlr_distance=distal_distance * scale, near_distance=near_distance * scale))
track = result_table(result, 'bins')
near, far, _, _, _ = bands(layer, scale, normalized=True)
np.testing.assert_allclose(track.coverage, near + far, atol=1e-12)
assert np.isfinite(track.dlr).all()
print(f'genome-span coverage: {len(track)} bins checked against the dense tally')

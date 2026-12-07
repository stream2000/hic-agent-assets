"""map_depth on a file of one bin size (a .hic converted at the call's resolution, a single-resolution cooler): the map
resolution is that size and no finer size is examined; an mcool with a finer layer is searched to it."""
import sys
from pathlib import Path

import cooler
import pandas as pd

from _fixture import SET, job, parameters, result_table

root = Path(sys.argv[1])
n, size = 40, 10_000
bins = cooler.binnify(pd.Series({'chr1': n * size, 'chr2': n * size}), size)
pixels = pd.DataFrame([(i, j, 200) for c in range(2) for i in range(c * n, (c + 1) * n) for j in range(i, (c + 1) * n)],
                      columns=['bin1_id', 'bin2_id', 'count'])
one = root / 'one.cool'
cooler.create_cooler(str(one), bins, pixels)
p = parameters('map_depth', search_to_bp=5000)
result = job(root / 'one', 'map_depth.py', {'map': str(one)}, p)
depth = pd.read_csv(result['tables']['depth'], sep='\t').iloc[0]
assert depth.map_resolution_bp == size and depth.finest_examined_bp == size, depth
assert depth.trans_share_nuclear == 0

# an mcool with a coarser and a finer layer: both examined, no one-size note
mc = root / 'two.mcool'
cooler.create_cooler(f'{mc}::/resolutions/{size}', bins, pixels)
cooler.zoomify_cooler(f'{mc}::/resolutions/{size}', str(root / 'zoom.mcool'), [size, 2 * size], chunksize=10_000_000)
result = job(root / 'two', 'map_depth.py', {'map': f'{root / "zoom.mcool"}::/resolutions/{2 * size}'}, p)
depth = pd.read_csv(result['tables']['depth'], sep='\t').iloc[0]
assert depth.finest_examined_bp == size, depth
assert depth.trans_share_nuclear == 0

# The fractional fixture has a large chr1–chrM contact that belongs to the whole file but outside all_nuclear.
# Sum the stored matrix independently, including the diagonal and counting each stored pixel once.
uri = SET / 'tests' / 'data' / 'cis_trans_probability' / 'map.cool'
clr = cooler.Cooler(str(uri))
labels = clr.bins()[:]['chrom'].tolist()
nuclear = {'chr1', 'chr2', 'chr3', 'chrX'}
nuclear_cis = nuclear_trans = whole_cis = whole_total = 0.
for i, j, value in clr.pixels()[:].itertuples(index=False, name=None):
    a, b = labels[i], labels[j]
    whole_total += value
    if a == b:
        whole_cis += value
    if a in nuclear and b in nuclear:
        if a == b:
            nuclear_cis += value
        else:
            nuclear_trans += value
depth_result = job(root / 'nuclear_depth', 'map_depth.py', {'map': str(uri)}, {**p, 'map_resolution': False})
depth = pd.read_csv(depth_result['tables']['depth'], sep='\t', float_precision='round_trip').iloc[0]
share_result = job(root / 'nuclear_share', 'cis_trans.py', {'map': str(uri)},
                   parameters('cis_trans_probability', resolution=10_000, cis_distance_bin_width=10_000))
share = pd.read_csv(share_result['tables']['summary'], sep='\t', float_precision='round_trip').iloc[0]
assert depth.total_contacts == whole_total and depth.cis_contacts == whole_cis
assert depth.trans_contacts == whole_total - whole_cis
assert abs(depth.cis_share - whole_cis / whole_total) < 5e-7
assert depth.trans_share_nuclear == share.trans_fraction == nuclear_trans / (nuclear_cis + nuclear_trans)
definition = depth_result['facts']['trans_share_nuclear_definition']
assert 'all_nuclear' in definition and 'stored values' in definition and 'main diagonal included in cis' in definition

# Keep the depth figures available for square storage, which does not define the new upper-triangle share.
square = str(root / 'square.cool')
cooler.create_cooler(square, bins, pixels, symmetric_upper=False)
square_result = job(root / 'square', 'map_depth.py', {'map': square}, {**p, 'map_resolution': False})
square_depth = result_table(square_result, 'depth').iloc[0]
assert square_depth.total_contacts == square_depth.cis_contacts == pixels['count'].sum()
assert pd.isna(square_depth.trans_share_nuclear)

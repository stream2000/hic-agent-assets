"""map_depth on a file of one bin size (a .hic converted at the call's resolution, a single-resolution cooler): the map
resolution is that size, and the note says no finer size was examined and how to examine one; an mcool with a finer
layer is searched to it, with no such note."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters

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
assert 'only bin size of the file read' in depth.map_resolution_note and 'resolution=' in depth.map_resolution_note, depth
assert any('no finer size was examined' in x for x in result.get('notes', [])), result.get('notes')

# an mcool with a coarser and a finer layer: both examined, no one-size note
mc = root / 'two.mcool'
cooler.create_cooler(f'{mc}::/resolutions/{size}', bins, pixels)
cooler.zoomify_cooler(f'{mc}::/resolutions/{size}', str(root / 'zoom.mcool'), [size, 2 * size], chunksize=10_000_000)
result = job(root / 'two', 'map_depth.py', {'map': f'{root / "zoom.mcool"}::/resolutions/{2 * size}'}, p)
depth = pd.read_csv(result['tables']['depth'], sep='\t').iloc[0]
assert depth.finest_examined_bp == size and 'only bin size' not in depth.map_resolution_note, depth
assert not any('no finer size was examined' in x for x in result.get('notes', [])), result.get('notes')
print('map_depth one-size note ok')

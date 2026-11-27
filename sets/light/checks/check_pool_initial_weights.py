"""Initialize pooled ICE from eligible members and retain the same balanced solution."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import toy
from _hic import pool_maps

root = Path(sys.argv[1])
def integer_map(label, scale):
    raw = toy(root / f'{label}-raw.cool', ('chr1', 'chr2'), scale=scale)
    path = root / f'{label}.cool'
    trans = pd.DataFrame({'bin1_id': [0, 1, 2], 'bin2_id': [25, 26, 27], 'count': [20, 30, 60]})
    pixels = pd.concat([raw.pixels()[:], trans], ignore_index=True).sort_values(['bin1_id', 'bin2_id'])
    cooler.create_cooler(str(path), raw.bins()[:], pixels, dtypes={'count': 'int32'})
    return cooler.Cooler(str(path))


a, b, c = [integer_map(label, i) for i, label in enumerate('abc', start=1)]
for clr, cis in [(a, True), (b, True), (c, False)]:
    cooler.balance_cooler(clr, cis_only=cis, store=True)
members = [{'label': label, 'path': clr.uri} for label, clr in zip('abc', (a, b, c))]
cold, cold_facts, _ = pool_maps(members, root / 'cold.cool')
warm, warm_facts, notes = pool_maps(members, root / 'warm.cool', initialize_from_members=True)
assert warm_facts['initial_weight_members'] == ['a', 'b']
assert cold_facts['converged'] and warm_facts['converged']
assert warm_facts['balance_params']['cis_only'] and warm_facts['merge_tool'] == 'hictk'
assert warm_facts['balance_pixels'] == 'cis only'
np.testing.assert_array_equal(cooler.Cooler(warm).pixels()[:], cooler.Cooler(cold).pixels()[:])
np.testing.assert_allclose(cooler.Cooler(warm).bins()[:].weight, cooler.Cooler(cold).bins()[:].weight, rtol=.003)
assert any('initialized from' in note for note in notes)

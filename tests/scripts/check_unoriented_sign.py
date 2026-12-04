"""A contig no orientation track can sign has no A side: E1 is empty there, its vector (signed by the bin of largest
loading) stays in the raw column, and the summary counts the region so the validity problem fires."""
import sys
from pathlib import Path

from _fixture import N, compartment, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('scaffold_33',))
result = compartment(root / 'no-reference', clr, view='chrom', axis='gc')
track = result_table(result, 'e1')
assert track.E1.isna().all() and track.E1_raw.notna().sum() == N and track.GC.isna().all()
assert track.loc[track.E1_raw.abs().idxmax(), 'E1_raw'] > 0
assert not track.oriented.any()
assert result['facts']['regions_unoriented'] == ['scaffold_33']
# the summary counts them, so the declared validity problem fires on the call (a whole map with no A/B sign must not be
# written only in a side file)
summary = result_table(result, 'summary').iloc[0]
assert int(summary.regions_unoriented) == 1 and int(summary.regions_with_axis) == 1 and int(summary.bins_with_E1) == 0
import yaml
from _fixture import SET
spec = yaml.safe_load((SET / 'measures' / 'compartment_eigenvector.yaml').read_text())
problem = next(p for p in spec['problems'] if p['count'] == 'regions_unoriented')
assert problem['kind'] == 'validity' and problem['when'] == 'regions_unoriented > 0'

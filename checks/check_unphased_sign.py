"""An unmatched contig retains E1 with a reproducible conventional sign."""
import sys
from pathlib import Path

from _fixture import N, compartment, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('scaffold_33',))
result = compartment(root / 'no-reference', clr, view='chrom', axis='gc')
track = result_table(result, 'e1')
assert track.E1.notna().sum() == N and track.GC.isna().all()
assert track.loc[track.E1.abs().idxmax(), 'E1'] > 0
assert not track.orientation_phased.any()
assert result['facts']['regions_unphased'] == ['scaffold_33']
assert any('largest absolute loading' in note for note in result['notes'])
# the summary counts them, so the declared validity problem fires on the call (a whole map with no A/B sign must not be
# written only in a side file)
summary = result_table(result, 'summary').iloc[0]
assert int(summary.regions_unphased) == 1 and int(summary.regions_with_axis) == 1
import yaml
from _fixture import SET
spec = yaml.safe_load((SET / 'measures' / 'compartment_eigenvector.yaml').read_text())
problem = next(p for p in spec['problems'] if p['count'] == 'regions_unphased')
assert problem['kind'] == 'validity' and problem['when'] == 'regions_unphased > 0'

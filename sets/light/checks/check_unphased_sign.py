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

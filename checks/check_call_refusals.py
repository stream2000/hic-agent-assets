"""A call the recipe cannot run is refused in the job's first step, with one sentence saying what is missing and what
can be passed (the runtime has no declared pre-call rule; the reason reaches the call's problem from the job log). Each case is one that failed in a real run:

- open_chromatin_index distal_scope=cis with the default local_distance_bp null (every job failed):
  refused before the map is read, naming local_distance_bp=20000000 (Chandra et al. 2015) and distal_scope=genome.
- site_track_profile / insulation_profile flank not a whole number of bins (500 kb on a 40 kb map):
  the message gives the two nearest multiples and picks neither.
- tracks given as a dict {sample: path} (site_track_profile, e1_concordance): the
  dict carries no condition; the message says to pass the measure's result itself.
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from _fixture import RECIPES, job, parameters

root = Path(sys.argv[1])


def refused(fn):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    raise AssertionError('not refused')


# 211: the map path does not exist, so the refusal comes before the map is opened
said = refused(lambda: job(root / 'oci', 'oci.py', {'map': str(root / 'no-such.cool')},
                           parameters('open_chromatin_index', distal_scope='cis')))
for w in ('distal_scope=cis needs local_distance_bp', 'local_distance_bp=20000000', 'Chandra', 'distal_scope=genome'):
    assert w in said, (w, said)

spec = importlib.util.spec_from_file_location('stp', RECIPES / 'site_track_profile.py')
stp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stp)
sites = pd.DataFrame({'chrom': ['chr1'], 'start': [1_000_000], 'end': [1_000_100], 'strand': ['+']})
# 132: 500 kb on 40 kb bins; the nearest multiples 480 kb and 520 kb, neither chosen
said = refused(lambda: stp.windows(sites, parameters('insulation_profile'), 40_000))
assert 'nearest multiples are 480000 and 520000' in said and 'pass flank= one of them' in said, said
said = refused(lambda: stp.windows(sites, parameters('insulation_profile', flank=10_000), 40_000))
assert 'nearest multiples are 40000 and 80000' in said, said
assert stp.windows(sites, parameters('insulation_profile', flank=480_000), 40_000)[3] == 12   # a multiple runs

# tracks as a dict
said = refused(lambda: stp.read_track_inputs({'s1': 'a.tsv', 's2': 'b.tsv'}))
assert 'pass the result itself' in said and 'a dict of 2 entries' in said, said
said = refused(lambda: job(root / 'e1c', 'concordance.py', {'tracks': {'s1': 'a.tsv', 's2': 'b.tsv'}},
                           parameters('e1_concordance')))
assert 'compartment_eigenvector result' in said and 'dict of 2 entries' in said, said
print('ok: oci cis without local_distance_bp, flank off the bin grid and dict tracks are refused with what to pass')

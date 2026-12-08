"""A call the recipe cannot run is refused in the job's first step, with one sentence saying what is missing and what
can be passed (the runtime has no declared pre-call rule; the reason reaches the call's problem from the job log). Each case is one that failed in a real run:

- open_chromatin_index distal_scope=cis with the default local_distance_bp null (every job failed):
  refused before the map is read, naming local_distance_bp=20000000 and distal_scope=genome.
- tracks given as a dict {sample: path} (site_track_profile, e1_concordance): the
  dict carries no condition; the message names the measure's result to pass.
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
for w in ('local_distance_bp=20000000', 'distal_scope=genome'):
    assert w in said, (w, said)

spec = importlib.util.spec_from_file_location('stp', RECIPES / 'site_track_profile.py')
stp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stp)
# tracks as a dict
said = refused(lambda: stp.read_track_inputs({'s1': 'a.tsv', 's2': 'b.tsv'}))
assert 'dict' in said, said
said = refused(lambda: job(root / 'e1c', 'concordance.py', {'tracks': {'s1': 'a.tsv', 's2': 'b.tsv'}},
                           parameters('e1_concordance')))
assert 'compartment_eigenvector result' in said, said
print('ok: oci cis without local_distance_bp and dict tracks are refused with what to pass')

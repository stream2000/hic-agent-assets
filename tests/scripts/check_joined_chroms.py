"""Measures that join two kinds of objects (joined_inputs) read them on the chromosomes every input covers
(_hic.joined_chroms): a table a call made covers the chromosomes that call read (job input_chroms), a given file every
chromosome. anchor_overlap with boundaries read on the autosomes and loops on the autosomes and X leaves the X loops
out and says so in the facts (with no scope given, an X loop counts as at no boundary, as before); reference_loops records the chromosomes its calls read (facts chroms) and, with domains read on fewer, says
which loops it left out; joined_chroms_of narrows a measure's own chromosome list (site_pair_contacts)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import job, parameters, result_table
from _hic import joined_chroms, joined_chroms_of

root = Path(sys.argv[1])
loops = root / 'loops.bedpe'
loops.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\n'
                 'chr2\t1000\t2000\tchr2\t50000\t51000\n'
                 'chrX\t1000\t2000\tchrX\t50000\t51000\n')
sites = root / 'sites.bed'
sites.write_text('chr1\t1500\t1600\nchr2\t9000\t9100\n')
scope = {'loops': {'': {'chroms': 'all_nuclear', 'read': ['chr1', 'chr2', 'chrX']}},
         'sites': {'bounds': {'chroms': 'autosomes', 'read': ['chr1', 'chr2']}}}

# anchor_overlap: the boundaries hold no X (read on the autosomes); with the scope the X loop is left out, without
# it the X loop counts as at no boundary (loops_at_sites); the boundaries' share is the same either way
p = parameters('anchor_overlap')
for direction, n_col, counts, shares in (('sites_at_anchors', 'n_sites', (2, 2), (1 / 2, 1 / 2)),
                                         ('loops_at_sites', 'n_loops', (3, 2), (1 / 3, 1 / 2))):
    plain = job(root / f'plain-{direction}', 'anchor_overlap.py', {'sites': {'bounds': str(sites)}, 'loops': str(loops)},
                {**p, 'direction': direction})
    joined = job(root / f'joined-{direction}', 'anchor_overlap.py', {'sites': {'bounds': str(sites)}, 'loops': str(loops)},
                 {**p, 'direction': direction}, input_chroms=scope)
    a, b = result_table(plain, 'shares').iloc[0], result_table(joined, 'shares').iloc[0]
    assert (a[n_col], b[n_col]) == counts, (direction, a[n_col], b[n_col])
    assert np.allclose([a.share, b.share], shares), (direction, a.share, b.share)
    assert 'joined_chroms' not in plain['facts']
    said = joined['facts']['joined_chroms']
    assert said.startswith('read on the chromosomes every joined input covers: chrX left out') and \
        "sites bounds's chroms is autosomes" in said and 'loops' not in said.split('(')[1], said
    assert joined['facts']['objects_left_out'] == {'loops given': 1}, joined['facts']

# reference_loops: the calls' chromosomes recorded; domains read on chr1 only leave the chr2 and X loops out (said)
domains = root / 'domains.bed'
domains.write_text('chr1\t1000\t51000\n')
p = parameters('reference_loops', set='union', match_tolerance_bp=0)
calls = {'a': str(loops)}
made = {'calls': {'a': {'chroms': 'all_nuclear', 'read': ['chr1', 'chr2', 'chrX']}}}
res = job(root / 'ref', 'reference_loops.py', {'calls': calls}, p, input_chroms=made)
assert res['facts']['chroms'] == ['chr1', 'chr2', 'chrX'] and 'joined_chroms' not in res['facts'], res['facts']
res = job(root / 'ref-domains', 'reference_loops.py', {'calls': calls, 'domains': str(domains)}, p,
          input_chroms={**made, 'domains': {'': {'chroms': ['chr1'], 'read': ['chr1']}}})
assert res['facts']['chroms'] == ['chr1'], res['facts']
assert res['facts']['joined_chroms'].startswith('read on the chromosomes every joined input covers: chr2, chrX left out'), res['facts']
assert res['facts']['objects_left_out'] == {'loops': 2}, res['facts']
assert len(result_table(res, 'loops')) == 1
assert 'chroms' not in job(root / 'ref-given', 'reference_loops.py', {'calls': calls}, p)['facts']

# the helper alone: no scope keeps every object; a pair counts only with both anchors covered
masks, facts = joined_chroms({}, {'x': pd.Series(['chr1', 'chrY'])})
assert masks['x'].all() and facts == {}
job_ = {'input_chroms': {'a': {'': {'chroms': 'autosomes', 'read': ['chr1', 'chr2']}}}}
masks, facts = joined_chroms(job_, {'pairs': (np.array(['chr1', 'chr1']), np.array(['chr1', 'chrX']))})
assert list(masks['pairs']) == [True, False] and facts['objects_left_out'] == {'pairs': 1}
assert joined_chroms_of(job_, ['chr1', 'chr2', 'chrX']) == (
    ['chr1', 'chr2'], {'joined_chroms': "read on the chromosomes every joined input covers: chrX left out (a's chroms "
                                        "is autosomes)"})
assert joined_chroms_of({}, ['chr1', 'chrX']) == (['chr1', 'chrX'], {})
print('ok')

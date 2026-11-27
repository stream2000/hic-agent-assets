"""Boundary comparisons take another caller's calls beside the insulation calls (one row per caller), domain tables
become boundaries by the gap rule (ends for nested domains), the insulation rows do not change when a caller is added,
every consensus boundary carries the other condition's insulation depth, and the held-out check reads one replicate's
one-type calls on the other replicate (a call only one replicate makes reads no deeper there)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import BIN, job, parameters, result_table
from _boundary_calls import domain_boundaries, window_on_grid

root = Path(sys.argv[1])
n = 60
DIPS = {'A': {10: -1., 20: -1., 30: -1., 40: -1.}, 'B': {10: -1., 20: -1., 30: -1., 50: -1.}}
CALLED = {'A': {10, 20, 30, 40}, 'B': {10, 20, 50}}       # B dips at bin 30 without calling it
NOISE = {'A1': 45}                                         # a dip and a call in one replicate only


def track(cond, path, label=''):
    i = np.arange(n)
    score = np.array([DIPS[cond].get(k, -1. if NOISE.get(label) == k else 0.) for k in i])
    called = CALLED[cond] | ({NOISE[label]} if label in NOISE else set())
    frame = pd.DataFrame({'chrom': 'chr1', 'start': i * BIN, 'end': (i + 1) * BIN, 'is_bad_bin': False,
                          'log2_insulation_score': score, 'n_valid_pixels': 10,
                          'boundary_strength': np.where(score < 0, 1., np.nan),
                          'is_boundary': [k in called for k in i], 'evaluable': (i >= 3) & (i < n - 3),
                          'window_bp': 3 * BIN})
    frame.to_csv(path, sep='\t', index=False)
    return path


DOMAINS = {'A': [(2000, 9000), (11000, 19000), (21000, 45000)], 'B': [(2000, 9000), (11000, 52000)]}
tracks, calls = [], []
for cond in 'AB':
    for rep in (1, 2):
        label = f'{cond}{rep}'
        tracks.append({'label': label, 'group': cond, 'path': str(track(cond, root / f'{label}.tsv', label))})
        out = root / 'work' / 'jobs' / 'dihmm_domains' / f'{label}-0000' / 'out'
        out.mkdir(parents=True)
        pd.DataFrame(DOMAINS[cond], columns=['start', 'end']).assign(chrom='chr1')[['chrom', 'start', 'end']].to_csv(
            out / 'domains.tsv', sep='\t', index=False)
        calls.append({'label': label, 'group': cond, 'path': str(out / 'domains.tsv')})

p = parameters('boundary_consensus_retention', null_draws=20, window=3 * BIN)   # the fixture's tracks
alone = result_table(job(root / 'alone', 'boundary_consensus.py', {'tracks': tracks}, p), 'pairs')
both_result = job(root / 'both', 'boundary_consensus.py', {'tracks': tracks, 'calls': calls}, p)
both = result_table(both_result, 'pairs').set_index('caller')
assert list(both.index) == ['insulation', 'dihmm_domains'], list(both.index)
ins = both.loc['insulation']
for col in ('n_A', 'n_B', 'matched_A_in_B', 'only_A', 'only_B', 'only_A_partial', 'only_A_none'):
    assert ins[col] == alone.iloc[0][col], col
assert (ins.n_A, ins.n_B, ins.matched_A_in_B, ins.only_A) == (4, 3, 2, 2)
# A-only at bins 30 (B dips as deep as at the shared boundaries) and 40 (no dip in B)
assert ins.matched_A_depth_in_B_q25 == 1 and ins.only_A_depth_in_B_median == 0.5
assert ins.only_A_above_matched_q25_in_B == 0.5 and ins.depth_B_background_median == 0
dihmm = both.loc['dihmm_domains']
# gap midpoints: A at 10 and 20 kb, B at 10 kb (Dixon's rule), on the tracks' grid
assert (dihmm.n_A, dihmm.n_B, dihmm.matched_A_in_B, dihmm.only_A, dihmm.only_A_none) == (2, 1, 1, 1, 1)
assert dihmm.only_A_above_matched_q25_in_B == 1
classes = result_table(both_result, 'classes')
assert set(classes.caller) == {'insulation', 'dihmm_domains'} and classes.other_depth.notna().all()
assert any('side by side' in note for note in both_result['notes'])

# held-out: A1's one-type calls 30, 40, 45 read on A2 (depth 1, 1, 0) and on B (1, 0, 0): differences 0, 1, 0; the
# A1-only call at 45 reads no deeper on A2 than on B. A2's (30, 40): 0, 1. B1's 50: 1 on B2, 0 on A.
held = result_table(both_result, 'heldout')
ins_h = held[held.caller.eq('insulation')].set_index(['condition', 'selected_on'])
a1 = ins_h.loc[('A', 'A1')]
assert (a1.read_on, a1.n_one_type, a1.n_matched) == ('A2', 3, 2), a1
assert a1.one_type_diff_median == 0 and np.isclose(a1.one_type_share_heldout_deeper, 1 / 3) and a1.matched_diff_median == 0
assert ins_h.loc[('A', 'A2')].one_type_diff_median == 0.5 and ins_h.loc[('B', 'B1')].one_type_diff_median == 1
assert ins.only_A_heldout_minus_B == 0.25 and ins.only_B_heldout_minus_A == 1
assert ins.only_A_heldout_minus_B_vs_matched == 0.25 and a1.one_type_minus_matched == 0   # no offset in the fixture
assert set(held.caller) == {'insulation', 'dihmm_domains'} and any('held-out check' in n for n in both_result['notes'])

given = {c['label']: str(Path(c['path'])) for c in calls}
named = result_table(job(root / 'named', 'boundary_consensus.py', {'tracks': tracks, 'calls': given},
                         {**p, 'caller_name': 'mine'}), 'pairs')
assert list(named.caller) == ['insulation', 'mine']

ret = result_table(job(root / 'ret', 'boundary_retention.py', {'tracks': tracks, 'calls': calls},
                       parameters('boundary_retention', null_draws=10, window=3 * BIN)), 'pairs')
assert set(ret.caller) == {'insulation', 'dihmm_domains'} and len(ret) == 24

nested, rule = domain_boundaries(pd.DataFrame({'chrom': 'chr1', 'start': [0, 10], 'end': [100, 50]}), 'auto', 400000)
assert rule == 'ends' and sorted(nested.position) == [0, 10, 50, 100]
# the window: 500 kb on the grid by default, a tie rounded up (cworld ceil); tracks at another window stop the call
assert parameters('boundary_consensus_retention')['window'] == 500000
assert [window_on_grid(500000, b) for b in (10000, 40000, 45000, 100000)] == [500000, 520000, 495000, 500000]
try:
    job(root / 'wrong', 'boundary_consensus.py', {'tracks': tracks}, parameters('boundary_consensus_retention'))
except Exception as exc:           # the recipe's message names the window to make the tracks with
    assert 'window=500000' in str(exc) and 'window=3000' in str(exc), exc
else:
    raise AssertionError('tracks at another window were accepted')
print('ok')

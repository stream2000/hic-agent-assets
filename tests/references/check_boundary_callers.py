"""Boundary comparisons take another caller's calls beside the insulation calls (one row per caller), domain tables
become boundaries by the gap rule (ends for nested domains), the insulation rows do not change when a caller is added,
every consensus boundary carries both conditions' local dips and the maps it was selected on, the specific boundaries are
split by the other condition's dip against the own (lost, weakened, kept), and the held-out check reads one replicate's
one-type calls on the other replicate (a call only one replicate makes has no dip there to read). A call table that
names the chromosomes otherwise than the tracks ('1' and 'chr1') is read under the tracks' names. DI-HMM gaps are
matched as regions, the tolerance counted once (a one-bin region reads as a position)."""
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
# A-only at bins 30 (B dips as deep as A there: kept) and 40 (no dip in B: lost); B-only at 50 (no dip in A: lost);
# the matched 10 and 20 dip alike in both
split = ('only_A_lost_in_B', 'only_A_weakened_in_B', 'only_A_kept_in_B', 'only_A_unreadable_in_B')
assert tuple(ins[c] for c in split) == (1, 0, 1, 0), ins[list(split)]
assert (ins.only_B_lost_in_A, ins.only_B_kept_in_A, ins.only_lost_A_minus_only_lost_B) == (1, 0, 0)
assert ins.matched_A_lost_in_B_share == 0 and ins.only_A_lost_share == 0.5
assert np.isnan(ins.only_A_lost_share_block_low)                    # one chromosome: no interval
dihmm = both.loc['dihmm_domains']
# gap midpoints: A at 10 and 20 kb, B at 10 kb (Dixon's rule), on the tracks' grid
assert (dihmm.n_A, dihmm.n_B, dihmm.matched_A_in_B, dihmm.only_A, dihmm.only_A_none) == (2, 1, 1, 1, 1)
assert (dihmm.only_A_lost_in_B, dihmm.only_A_kept_in_B) == (0, 1)     # B dips at 20 without a DI-HMM gap there
classes = result_table(both_result, 'classes')
assert set(classes.caller) == {'insulation', 'dihmm_domains'} and classes.other_dip.notna().all()
ins_c = classes[classes.caller.eq('insulation')].set_index(['condition', 'start'])
assert ins_c.loc[('A', 10 * BIN)].selected_on == 'A1;A2;B1;B2'                 # matched: both conditions' maps
assert ins_c.loc[('A', 40 * BIN)].selected_on == 'A1;A2;B1:low;B2:low'         # A-only: chosen low on B's maps
assert (ins_c.loc[('A', 40 * BIN)].ratio, ins_c.loc[('A', 30 * BIN)].ratio) == (0, 1)

# held-out: A1's one-type calls 30, 40, 45; B's dip there 1, 0, 0. On A1 (selected) the own dip is 1, 1, 1: lost 2 of
# 3. On A2 (held out) 1, 1, 0: 45, the A1-only call, has no dip to read, lost 1 of 2. A2's (30, 40) lose 1 of 2 on
# either. B1's 50: no dip in A, lost on B1 and on B2.
held = result_table(both_result, 'heldout')
ins_h = held[held.caller.eq('insulation')].set_index(['condition', 'selected_on', 'read'])
a1 = ins_h.loc[('A', 'A1;B1:low;B2:low', 'held_out')]
assert (a1.read_on, a1.n_one_type, a1.n_read, a1.n_lost, a1.n_kept) == ('A2', 3, 2, 1, 1), a1
a1s = ins_h.loc[('A', 'A1;B1:low;B2:low', 'selected')]
assert (a1s.read_on, a1s.n_read, a1s.n_lost) == ('A1', 3, 2) and np.isclose(a1s.share_lost, 2 / 3)
assert ins_h.loc[('A', 'A2;B1:low;B2:low', 'held_out')].share_lost == 0.5
assert ins_h.loc[('B', 'B1;A1:low;A2:low', 'held_out')].share_lost == 1
assert np.isclose(ins.only_A_lost_in_B_selected, 7 / 12) and ins.only_A_lost_in_B_held_out == 0.5
assert ins.only_B_lost_in_A_held_out == 1
assert set(held.caller) == {'insulation', 'dihmm_domains'}

given = {c['label']: str(Path(c['path'])) for c in calls}
named = result_table(job(root / 'named', 'boundary_consensus.py', {'tracks': tracks, 'calls': given},
                         {**p, 'caller_name': 'mine'}), 'pairs')
assert list(named.caller) == ['insulation', 'mine']
# a call table naming the chromosome '1' against tracks naming it 'chr1' (as one DI-HMM run against another's tracks):
# the calls take the tracks' name before they are placed on the grid, so the counts are those of the 'chr1' tables
(root / 'alias-calls').mkdir()
alias = {}
for c in calls:
    frame = pd.read_csv(c['path'], sep='\t', dtype={'chrom': str}).assign(chrom='1')
    alias[c['label']] = str(root / 'alias-calls' / f'{c["label"]}.tsv')
    frame.to_csv(alias[c['label']], sep='\t', index=False)
aliased = result_table(job(root / 'alias', 'boundary_consensus.py', {'tracks': tracks, 'calls': alias},
                           {**p, 'caller_name': 'mine'}), 'pairs').set_index('caller').loc['mine']
for col in ('n_A', 'n_B', 'matched_A_in_B', 'only_A', 'only_A_none', 'only_A_lost_in_B', 'only_A_kept_in_B'):
    assert aliased[col] == dihmm[col], (col, aliased[col], dihmm[col])

ret = result_table(job(root / 'ret', 'boundary_retention.py', {'tracks': tracks, 'calls': calls},
                       parameters('boundary_retention', null_draws=10, window=3 * BIN)), 'pairs')
assert set(ret.caller) == {'insulation', 'dihmm_domains'} and len(ret) == 24

# DI-HMM gaps are regions (Dixon et al. 2012 SI p. 9): matched when the space between two regions is within the
# tolerance, counted once. A's wide gap (bins 20-29, midpoint 25; A2's 21-29) and B's one-bin gap at 31 are 2 bins
# apart: matched (their midpoints are 6.5 bins apart: not). A's gap at bin 40 and B's at 43 are 3 bins apart: not
# matched (widening both regions by the tolerance would match them). The insulation rows do not move.
WIDE = {'A1': [(2000, 20000), (30000, 40000), (41000, 55000)], 'A2': [(2000, 21000), (30000, 40000), (41000, 55000)],
        'B1': [(2000, 31000), (32000, 43000), (44000, 55000)], 'B2': [(2000, 31000), (32000, 43000), (44000, 55000)]}
wide = []
for c in calls:
    out = root / 'wide' / 'jobs' / 'dihmm_domains' / f'{c["label"]}-0000' / 'out'
    out.mkdir(parents=True)
    pd.DataFrame(WIDE[c['label']], columns=['start', 'end']).assign(chrom='chr1')[['chrom', 'start', 'end']].to_csv(
        out / 'domains.tsv', sep='\t', index=False)
    wide.append({**c, 'path': str(out / 'domains.tsv')})
wide_result = job(root / 'wide-run', 'boundary_consensus.py', {'tracks': tracks, 'calls': wide}, p)
wr = result_table(wide_result, 'pairs').set_index('caller')
w = wr.loc['dihmm_domains']
assert (w.n_A, w.n_B, w.matched_A_in_B, w.matched_B_in_A, w.only_A, w.only_B) == (2, 2, 1, 1, 1, 1), w
for col in ('n_A', 'n_B', 'matched_A_in_B', 'only_A', 'only_B', 'only_A_partial', 'only_A_none'):
    assert wr.loc['insulation'][col] == alone.iloc[0][col], col
wb = result_table(wide_result, 'boundaries')
wb = wb[wb.caller.eq('dihmm_domains')].set_index(['condition', 'start'])
# the consensus boundary at the median position of its calls, its region from the median first to the median last bin
assert (wb.loc[('A', 25000)].first_bin, wb.loc[('A', 25000)].last_bin) == (20000, 29000), wb
assert (wb.loc[('B', 31000)].first_bin, wb.loc[('B', 31000)].last_bin) == (31000, 31000), wb
nl = result_table(wide_result, 'null').set_index(['caller', 'condition'])
assert np.isclose(nl.loc[('dihmm_domains', 'A')].observed, w.share_A_in_B), (nl, w)  # the null reads the same rule
rw = result_table(job(root / 'wide-ret', 'boundary_retention.py', {'tracks': tracks, 'calls': wide},
                      parameters('boundary_retention', null_draws=10, window=3 * BIN)), 'pairs')
rw = rw[rw.caller.eq('dihmm_domains')].set_index(['sample_a', 'sample_b'])
assert rw.loc[('A1', 'B1')].n_retained_in_b == 1 and rw.loc[('A1', 'A2')].n_retained_in_b == 2, rw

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

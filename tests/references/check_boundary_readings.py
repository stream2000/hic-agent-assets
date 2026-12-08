"""Readings of the boundary comparisons that sit beside their main reading: the local dip at fixed boundaries
(boundary_insulation_change: the dip against the highest score within one window on each side, which equals scipy's
peak prominence bounded to that window at a minimum with no deeper one nearby), and the consensus counts under the
other replicate rules and radii (boundary_consensus_retention by_replicates.tsv, by_radius.tsv) with the strict
specific class (no call of the other condition nearby); the share of one condition's boundaries the other lacks (two
bounds and the per-replicate share); the flank level and background of the dip; both measures at a second window
(tracks_beside); the per-boundary recovery split at fixed positions and the floor sentence; the boundary count at one
shared cutoff and at half and double it, and domain number and size."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import peak_prominences

from _fixture import BIN, job, parameters, result_table
from _boundary import local_depth

root = Path(sys.argv[1])
n = 60
W = 3                        # window in bins: the local dip looks 3 bins to each side


def write(path, score, called, window=W):
    i = np.arange(n)
    pd.DataFrame({'chrom': 'chr1', 'start': i * BIN, 'end': (i + 1) * BIN, 'is_bad_bin': False,
                  'log2_insulation_score': score, 'n_valid_pixels': 10,
                  'boundary_strength': np.where(np.isin(i, list(called)), 1., np.nan),
                  'is_boundary': np.isin(i, list(called)), 'evaluable': (i >= 3) & (i < n - 3),
                  'window_bp': window * BIN}).to_csv(path, sep='\t', index=False)
    return str(path)


# --- the local dip against the scipy reference
score = np.zeros(n)
score[17:20], score[20], score[21:24] = [0.2, 0.5, 0.1], -1.0, [0.3, 0.0, 0.4]
track = pd.read_csv(write(root / 'one.tsv', score, {20}), sep='\t', dtype={'chrom': str})
pos = pd.DataFrame({'chrom': ['chr1', 'chr1'], 'start': [20 * BIN, 2 * BIN], 'end': [21 * BIN, 3 * BIN]})
got = local_depth(track, pos, W)
reference = peak_prominences(-score, [20], wlen=2 * W + 1)[0][0]
assert np.isclose(got[0], 1.4) and np.isclose(got[0], reference), (got, reference)
assert np.isfinite(got[1])          # bin 2 has a left flank of two bins: still read

# --- boundary_insulation_change: depth and local dip beside it
# A: dips of -0.8 at 20 and 40 in a flat track (depth 0.8, local 0.8); B: the same boundaries at -0.5 with raised flanks
# (0.5 within the window): depth 0.5 against the chromosome mean, local dip 1.0 against its flanks, so the two
# readings order A and B the other way
a = np.zeros(n)
a[[20, 40]] = -0.8
b = np.zeros(n)
for k in (20, 40):
    b[k - W:k + W + 1] = 0.5
    b[k] = -0.5
tracks = [{'label': f'A{r}', 'group': 'A', 'path': write(root / f'A{r}.tsv', a, {20, 40})} for r in (1, 2)]
tracks += [{'label': f'B{r}', 'group': 'B', 'path': write(root / f'B{r}.tsv', b, {20, 40})} for r in (1, 2)]
res = job(root / 'depth', 'boundary_depth.py', {'tracks': tracks},
          parameters('boundary_insulation_change', window=W * BIN, reference_condition='A'))
summary = result_table(res, 'summary').set_index('sample')
assert np.isclose(summary.loc['B1', 'held_out_median_depth'], 0.5) and np.isclose(summary.loc['A2', 'held_out_median_depth'], 0.8)
assert np.isclose(summary.loc['B1', 'held_out_median_local_depth'], 1.0)
assert np.isclose(summary.loc['A2', 'held_out_median_local_depth'], 0.8)
by_chrom = result_table(res, 'by_chrom').set_index('sample')
assert np.isclose(by_chrom.loc['B2', 'held_out_median_local_depth'], 1.0)
# the flank level parts the two readings: B's flanks sit 0.5 above the chromosome mean, A's at it
assert np.isclose(summary.loc['B1', 'held_out_median_flank_level'], 0.5)
assert np.isclose(summary.loc['A2', 'held_out_median_flank_level'], 0.0)
assert np.isclose(summary.loc['B1', 'held_out_median_local_depth'],
                  summary.loc['B1', 'held_out_median_depth'] + summary.loc['B1', 'held_out_median_flank_level'])
assert (summary.background_median_local_depth >= 0).all() and np.isfinite(summary.background_median_depth).all()
# held out with two reference maps: no map is read at its own calls
assert (summary.held_out_n_selected_on_read == 0).all() and (summary.held_out_selected_on_read_mixed == 0).all()
# a fixed set whose table names the chromosome bare ('1') read on tracks that call it chr1: the same positions, the
# same depths (one chromosome name map, _hic.name_map), never a silent miss. Its selected_on column (as
# reference_boundaries writes it: the pooled members A1;A2) marks A's maps as selected on both positions, B's not: mixed
for name, chrom in (('chr', 'chr1'), ('bare', '1')):
    path = root / f'fixed-{name}.tsv'
    pd.DataFrame({'chrom': chrom, 'start': [20 * BIN, 40 * BIN], 'end': [21 * BIN, 41 * BIN],
                  'selected_on': 'A1;A2'}).to_csv(path, sep='\t', index=False)
    fixed = job(root / f'depth-fixed-{name}', 'boundary_depth.py', {'tracks': tracks, 'boundaries': str(path)},
                parameters('boundary_insulation_change', window=W * BIN, reference_condition='A'))
    got = result_table(fixed, 'summary').set_index('sample')
    assert np.isclose(got.loc['B1', 'median_depth'], 0.5) and np.isclose(got.loc['A1', 'median_local_depth'], 0.8), got
    assert np.isclose(got.loc['B1', 'median_local_depth'], 1.0), got
    assert list(got.n_selected_high) == [2, 2, 0, 0] and list(got.selected_on_read_mixed) == [1, 1, 0, 0], got
# boundary_per_boundary_change: beside each boundary's effect, the reference condition's depth it starts from
# (reference_mean, as the effect reads it). A's maps dip 0.8 and 0.6, B's 0.5 and 0.3 at the same two positions:
# unpaired, the mean of A's unit means (0.7), effect -0.3; with a design that pairs both B maps to A1 (units u1, u2),
# the paired controls averaged per unit (0.8), effect the mean pair difference -0.4
pb = []
for label, depth in (('A1', 0.8), ('A2', 0.6), ('B1', 0.5), ('B2', 0.3)):
    x = np.zeros(n)
    x[[20, 40]] = -depth
    pb.append({'label': label, 'group': label[0], 'path': write(root / f'pb-{label}.tsv', x, {20, 40})})
pp = parameters('boundary_per_boundary_change', window=W * BIN, reference_condition='A')
un = job(root / 'per-boundary', 'boundary_per_boundary.py', {'tracks': pb, 'boundaries': str(root / 'fixed-chr.tsv')}, pp)
ub = result_table(un, 'boundaries')
dp = result_table(un, 'depth')
assert (ub.design == 'unpaired').all() and np.allclose(ub.reference_mean, 0.7) and np.allclose(ub.effect, -0.3), ub
assert np.allclose(ub.reference_mean, dp[['A1', 'A2']].mean(axis=1)), (ub, dp)
pd.DataFrame({'sample': ['A1', 'A2', 'B1', 'B2'], 'condition': ['A', 'A', 'B', 'B'], 'unit': ['u1', 'u2', 'u1', 'u2'],
              'paired_control': ['', '', 'A1', 'A1']}).to_csv(root / 'pb-design.tsv', sep='\t', index=False)
pr = job(root / 'per-boundary-paired', 'boundary_per_boundary.py',
         {'tracks': pb, 'boundaries': str(root / 'fixed-chr.tsv'), 'design': str(root / 'pb-design.tsv')}, pp)
prb = result_table(pr, 'boundaries')
assert (prb.design == 'paired').all() and np.allclose(prb.reference_mean, 0.8), prb
assert np.allclose(prb.effect, -0.4), prb
# a second window (tracks_beside, made by the core at window_beside): B's dips are deeper there
b2 = np.zeros(n)
b2[[20, 40]] = -2.0
side = [{**t, 'path': write(root / f'side-{t["label"]}.tsv', a if t['group'] == 'A' else b2, {20, 40}, 2 * W)}
        for t in tracks]
wres = job(root / 'depth-window', 'boundary_depth.py', {'tracks': tracks, 'tracks_beside': side},
           parameters('boundary_insulation_change', window=W * BIN, window_beside=2 * W * BIN, reference_condition='A'))
bw = result_table(wres, 'by_window').set_index(['sample', 'window_bp'])
assert np.isclose(bw.loc[('B1', W * BIN), 'held_out_median_depth'], 0.5)
assert np.isclose(bw.loc[('B1', 2 * W * BIN), 'held_out_median_depth'], 2.0)
assert wres['facts']['window_beside_bp'] == 2 * W * BIN
said = wres['facts']['on_these_data']           # printed under the main reading: what these data say
assert said[0].startswith('the depth and the local dip at the held-out positions order the conditions the other way'), said
assert 'flank level' in said[0] and any(x.startswith('the local dip at the held-out positions is') for x in said), said
assert any(x.startswith('at the second window') for x in said), said
# per-boundary recovery at fixed positions (recovery.tsv). R1 and R2 dip 0.8 at five boundaries (10 to 50), R3 at the
# first four (50 flat: not its call, and as the denominator of one reference map against the other it is no dip, so
# that position is not read there). The baseline C (C1 flat, C2 dip 0.4: mean 0.2) gives gains (x - 0.2) / (R - 0.2).
# B: 10, 20 dip 0.8 (gain 1); 30 dips 0.3 below its left flank and 0.9 below its right (raised to 0.6): gain 1/6 on both
# flanks, 7/6 on the higher one; 40 dip 0.45 (gain 5/12: partly); 50 dip 0.1 (below the baseline: not recovered).
# Callers R1, R2 read the five (R mean at 50: 0.4, gain -1/2), R3 its four. Both flanks: under 1/3 2/5, 2/5, 1/4 (mean
# 0.35), under 2/3 3/5, 3/5, 2/4 (0.5667); higher flank: under 1/3 1/5, 1/5, 0 (0.1333). One reference map against
# the others: R1's and R2's caller read R3 against R2 at 50, (0 - 0.2) / 0.6 < 1/3: 1/5 for one of the two maps, 0 for
# the other (R2 against R3 leaves 50 out: R3 has no dip there); R3's caller 0: mean 0.0667
sites = [10, 20, 30, 40, 50]
r_, r3 = np.zeros(n), np.zeros(n)
r_[sites] = -0.8
r3[sites[:4]] = -0.8
c2 = np.zeros(n)
c2[sites] = -0.4
b_ = np.zeros(n)
b_[sites] = [-0.8, -0.8, -0.3, -0.45, -0.1]
b_[31:34] = 0.6
rtracks = [{'label': f'R{k}', 'group': 'R', 'path': write(root / f'R{k}.tsv', r_ if k < 3 else r3,
                                                           set(sites) if k < 3 else set(sites[:4]))} for k in (1, 2, 3)]
rtracks += [{'label': f'C{k}', 'group': 'C', 'path': write(root / f'C{k}.tsv', np.zeros(n) if k == 1 else c2, set())}
            for k in (1, 2)]
rtracks += [{'label': f'B{k}', 'group': 'B', 'path': write(root / f'RB{k}.tsv', b_, set(sites))} for k in (1, 2)]
rres = job(root / 'recovery', 'boundary_depth.py', {'tracks': rtracks},
           parameters('boundary_insulation_change', window=W * BIN, reference_condition='R', baseline_condition='C'))
recovery_all = result_table(rres, 'recovery')
rec = recovery_all[recovery_all.flank_rule == 'lower'].set_index(['condition', 'rule'])
main = rec.loc[('B', 'gain')]
high = recovery_all[recovery_all.flank_rule == 'higher'].set_index(['condition', 'rule']).loc[('B', 'gain')]
assert high.role == 'flank' and np.isclose(high.share_not_recovered, 0.4 / 3) and (recovery_all.window_bp == W * BIN).all()
assert np.isclose(high.share_not_recovered + high.share_partly_recovered, 1.05 / 3), high
assert main.role == 'main' and main.baseline == 'C' and main.n_callers == 3 and np.isclose(main.n_positions, 14 / 3), main
assert np.isclose(main.share_not_recovered, 0.35) and np.isclose(main.share_partly_recovered, 1.7 / 3 - 0.35), main
assert np.isclose(main.share_recovered, 1 - 1.7 / 3) and np.isclose(main.share_under_half, 1.7 / 3), main
assert np.isclose(main.share_not_recovered_replicate, 0.35), main
assert np.isclose(main.share_not_recovered_reference_replicate, 0.2 / 3) and main.reference_floor_on == 'held_out', main
# two reference samples: the floor is the other against the calling one. Ra calls the five (dip 0.8); Rb dips 0.1 at 50
# and calls the first four. Ra's caller reads Rb against Ra: 0.1 / 0.8 under 1/3 at one of five; Rb's caller reads Ra
# against Rb: 1 at its four. Mean 0.1 (the end point, no baseline)
rb = r_.copy()
rb[50] = -0.1
pair_ref = [{'label': 'Ra', 'group': 'R', 'path': write(root / 'Ra.tsv', r_, set(sites))},
            {'label': 'Rb', 'group': 'R', 'path': write(root / 'Rb.tsv', rb, set(sites[:4]))}] + rtracks[-2:]
two_ref = result_table(job(root / 'recovery-two', 'boundary_depth.py', {'tracks': pair_ref},
                           parameters('boundary_insulation_change', window=W * BIN, reference_condition='R')), 'recovery')
two_main = two_ref[two_ref.role == 'main'].iloc[0]
assert two_main.reference_floor_on == 'selecting' and np.isclose(two_main.share_not_recovered_reference_replicate, 0.1), \
    two_main
ratio = rec.loc[('B', 'ratio')]          # end point: 0.375 and 0.5625 partly, 0.25 at 50 (R mean 0.4) not recovered
assert ratio.role == 'beside' and np.isclose(ratio.share_not_recovered, 0.4 / 3) and ('C', 'gain') not in rec.index
said = rres['facts']['on_these_data']
assert any("regains under 1/3, 1/3 to 2/3 and at least 2/3 of R's gain from C" in x and 'B 0.35 / 0.22 / 0.43 (0.57)' in x
           and 'its others' not in x and 'interval' not in x for x in said), said    # one chromosome: no block interval
assert any(x.startswith('not recovered read another way (main: both flanks at') and 'B: one rising flank 0.13' in x
           and 'apart' not in x for x in said), said
# split_at moves the cuts: at 1/2 and 3/4, 40 (5/12) is not recovered either
cut = job(root / 'recovery-cuts', 'boundary_depth.py', {'tracks': rtracks},
          parameters('boundary_insulation_change', window=W * BIN, reference_condition='R', baseline_condition='C',
                     split_at='1/2,3/4'))
cr = result_table(cut, 'recovery').set_index(['condition', 'rule', 'flank_rule']).loc[('B', 'gain', 'lower')]
assert np.isclose(cr.share_not_recovered, 1.7 / 3), cr
# the split's chromosome-block interval: per chromosome and caller the positions read and those under 1/3 and 2/3; the
# estimate is the callers' mean share, as in the table
import boundary_depth as bd  # noqa: E402
per = [pd.DataFrame({'n': [10.] * 8, 'third': [2., 3, 4, 5, 2, 3, 4, 5], 'two_thirds': [6.] * 8},
                    index=[f'chr{i}' for i in range(1, 9)]) for _ in range(2)]
iv = bd.split_intervals(per)
nr = iv['share_not_recovered']
assert np.isclose(nr['estimate'], 0.35) and nr['low'] < 0.35 < nr['high'] and nr['n_blocks'] == 8, nr
assert np.isclose(iv['share_recovered']['estimate'], 0.4) and np.isclose(iv['share_recovered']['low'], 0.4), iv
# the floor sentence names the samples whose dip is within a small multiple of their floor (C: no dip at all)
low = [x for x in said if 'times its own floor' in x]
assert low and 'C1' in low[0] and 'C2' not in low[0] and 'R1' not in low[0] and 'B1' not in low[0], said
# without a baseline the end point is the main rule; a reference of one map writes no recovery table
nb = job(root / 'recovery-ratio', 'boundary_depth.py', {'tracks': rtracks},
         parameters('boundary_insulation_change', window=W * BIN, reference_condition='R'))
nbr = result_table(nb, 'recovery')
assert nbr[nbr.flank_rule == 'lower'].set_index(['condition', 'rule']).loc[('B', 'ratio')].role == 'main'
assert not any('per boundary' in x for x in nb['facts']['on_these_data'])     # the sentence is for a recovery question
one = job(root / 'recovery-one', 'boundary_depth.py', {'tracks': rtracks[:1] + rtracks[3:]},
          parameters('boundary_insulation_change', window=W * BIN, reference_condition='R'))
assert 'recovery' not in (one.get('tables') or {}), one.get('tables')

given = job(root / 'given', 'boundary_depth.py', {'tracks': tracks, 'boundaries': tracks[0]['path']},
            parameters('boundary_insulation_change', window=W * BIN))
g = result_table(given, 'summary').set_index('sample')
assert np.isclose(g.loc['B1', 'median_depth'], 0.5) and np.isclose(g.loc['B1', 'median_local_depth'], 1.0)
assert 'local_definition' in given['facts']

# --- boundary_consensus_retention: A has three replicates, B two
# site 10: every replicate; 20, 26, 32: A1 and A2 only; 44: B1 and B2. All replicates: A {10}, B {10, 44}, so
# A-only 0, B-only 1 (-1); majority (two of three, two of two): A {10, 20, 26, 32}, A-only 3 (+2): the sign turns
calls = {'A1': {10, 20, 26, 32}, 'A2': {10, 20, 26, 32}, 'A3': {10}, 'B1': {10, 44}, 'B2': {10, 44}}
ctracks = []
for label, sites in calls.items():
    sc = np.zeros(n)
    sc[list(sites)] = -1.0
    ctracks.append({'label': label, 'group': label[0], 'path': write(root / f'c{label}.tsv', sc, sites)})
p = parameters('boundary_consensus_retention', null_draws=10, window=W * BIN)
cres = job(root / 'consensus', 'boundary_consensus.py', {'tracks': ctracks}, p)
pairs = result_table(cres, 'pairs').iloc[0]
assert (pairs.only_A, pairs.only_B, pairs.only_A_minus_only_B) == (0, 1, -1)
assert (pairs.only_A_none, pairs.only_B_none, pairs.only_none_A_minus_only_none_B) == (0, 1, -1)
rule = result_table(cres, 'by_replicates').astype({'min_replicates': str}).set_index('min_replicates')
assert list(rule.index) == ['all', 'majority', '1'], list(rule.index)
for col in ('n_A', 'n_B', 'only_A', 'only_B', 'only_A_minus_only_B', 'share_A_in_B'):
    assert rule.loc['all', col] == pairs[col], col          # the row at the call's value is the main row
assert (rule.loc['majority', 'min_replicates_a'], rule.loc['majority', 'min_replicates_b']) == (2, 2)
assert (rule.loc['majority', 'only_A'], rule.loc['majority', 'only_A_minus_only_B']) == (3, 2)
# one chromosome: fewer than three blocks, so no block interval (_stats.block_interval)
assert np.isnan(rule.loc['majority', 'only_A_minus_only_B_block_low']) and np.isnan(rule.loc['majority', 'only_A_minus_only_B_block_high'])
radius = result_table(cres, 'by_radius').set_index('tolerance_bins')
assert list(radius.index) == [1, 2, 4], list(radius.index)
for col in ('n_A', 'n_B', 'only_A_minus_only_B', 'share_A_in_B'):
    assert radius.loc[2, col] == pairs[col], col
# the share of one condition's boundaries the other lacks: B {10, 44} against A {10}: 44 lacks a consensus and any
# A call (0.5 both ways of counting); per replicate, B's own held-out replicate finds both, A's maps miss 44: 0.5
assert (pairs.evaluable_B_in_A, pairs.share_B_lacking_consensus_in_A, pairs.share_B_lacking_any_call_in_A) == (2, 0.5, 0.5)
assert (pairs.replicate_miss_B_own, pairs.replicate_miss_B_in_A, pairs.share_B_lacking_in_A_per_replicate) == (0, 0.5, 0.5)
# A {10} in B: nothing lacking; per replicate A3 held out misses 20, 26, 32 as B's maps do: 0 beyond A's own rate
assert (pairs.share_A_lacking_consensus_in_B, pairs.share_A_lacking_any_call_in_B) == (0, 0)
assert np.isclose(pairs.replicate_miss_A_own, 0.25) and np.isclose(pairs.replicate_miss_A_in_B, 0.25)
assert np.isclose(pairs.share_A_lacking_in_B_per_replicate, 0)
# the B-only 44: A has no dip there (lost in A); the matched 10 dips alike
assert (pairs.only_B_lost_in_A, pairs.only_B_kept_in_A, pairs.matched_B_lost_in_A_share) == (1, 0, 0)
# the same-type floor: A1's and A2's 20, 26, 32, which A3 does not call, have no dip on A3 (lost: 3 of 3 for those two
# ordered pairs; the other four have no such calls); B's replicates call alike, so B has none
assert (pairs.same_A_lost_share, pairs.same_A_lost_share_low, pairs.same_A_pairs) == (1, 1, 2), pairs
assert np.isnan(pairs.same_B_lost_share) and pairs.same_B_pairs == 0, pairs
floor = result_table(cres, 'floor')
assert len(floor) == 8 and floor[(floor.called_on == 'A1') & (floor.read_on == 'A3')].n_lost.iloc[0] == 3, floor
# one chromosome: no block interval of the gaps between the classes
assert np.isnan(pairs.matched_A_minus_only_A_block_low) and np.isnan(pairs.only_A_minus_only_B_block_high)
# four chromosomes, each with five matched and one specific boundary a side: matched leads only_A over the blocks,
# only_A and only_B do not part (every chromosome gives 0)
from boundary_consensus import class_gaps
four = [f'c{k}' for k in range(4) for _ in range(6)]
gaps = class_gaps((four, (['matched'] * 5 + ['only_none']) * 4, [False] * 24),
                  ([f'c{k}' for k in range(4)], ['only_partial'] * 4, [False] * 4))
assert gaps['matched_A_minus_only_A_block_low'] > 0 and gaps['only_A_minus_only_B_block_low'] == 0 == \
    gaps['only_A_minus_only_B_block_high'], gaps
reps = result_table(cres, 'replicates')
assert len(reps[(reps.condition == 'A') & (reps.held_out == 'A3') & (reps.read_condition == 'A')]) == 1
assert rule.loc['majority', 'share_A_lacking_consensus_in_B'] == 0.75          # A {10, 20, 26, 32}: three lack in B
# a second window (tracks_beside): B also calls 20 there
side = []
for t in ctracks:
    sites = calls[t['label']] | ({20} if t['group'] == 'B' else set())
    sc = np.zeros(n)
    sc[list(sites)] = -1.0
    side.append({**t, 'path': write(root / f'cside-{t["label"]}.tsv', sc, sites, 2 * W)})
wc = job(root / 'consensus-window', 'boundary_consensus.py', {'tracks': ctracks, 'tracks_beside': side},
         {**p, 'window_beside': 2 * W * BIN})
bw = result_table(wc, 'by_window').set_index('window_bp')
assert list(bw.index) == [W * BIN, 2 * W * BIN] and bw.loc[W * BIN, 'only_A_minus_only_B'] == pairs.only_A_minus_only_B
assert (bw.loc[2 * W * BIN, 'only_B'], bw.loc[2 * W * BIN, 'window']) == (2, 2 * W * BIN)
said = wc['facts']['on_these_data']
assert said[0].startswith("of A's boundaries B lacks 0 with no B consensus nearby (upper bound)"), said
assert 'per replicate' in said[0] and said[-1].startswith('at the second window'), said
# two replicates each: majority asks as much as all, so only all and 1 are written
two = [t for t in ctracks if t['label'] != 'A3']
rule2 = result_table(job(root / 'two', 'boundary_consensus.py', {'tracks': two}, p), 'by_replicates')
assert list(rule2.min_replicates.astype(str)) == ['all', '1'], list(rule2.min_replicates)
# chromosome names: B's tracks name the chromosome '1', A's 'chr1' (a pooled map against single maps); A cannot evaluate
# 44, so B's 44 is truly not evaluable in A. The counts are those of the same tracks under one name: B's 10 matched,
# 44 not evaluable, never both not evaluable for the name alone
alias, same = [], []
for t in ctracks:
    frame = pd.read_csv(t['path'], sep='\t', dtype={'chrom': str})
    if t['group'] == 'A':
        frame.loc[frame.start.eq(44 * BIN), 'evaluable'] = False
    frame.to_csv(root / f'a{t["label"]}.tsv', sep='\t', index=False)
    same.append({**t, 'path': str(root / f'a{t["label"]}.tsv')})
    if t['group'] == 'B':
        frame = frame.assign(chrom='1')
        frame.to_csv(root / f'a1{t["label"]}.tsv', sep='\t', index=False)
    alias.append({**t, 'path': str(root / (f'a1{t["label"]}.tsv' if t['group'] == 'B' else f'a{t["label"]}.tsv'))})
named_pairs = result_table(job(root / 'consensus-alias', 'boundary_consensus.py', {'tracks': alias}, p), 'pairs').iloc[0]
same_pairs = result_table(job(root / 'consensus-same', 'boundary_consensus.py', {'tracks': same}, p), 'pairs').iloc[0]
for col in ('n_A', 'n_B', 'matched_A_in_B', 'matched_B_in_A', 'only_B', 'not_evaluable_A_in_B', 'not_evaluable_B_in_A',
            'evaluable_B_in_A', 'share_B_lacking_consensus_in_A'):
    assert named_pairs[col] == same_pairs[col], (col, named_pairs[col], same_pairs[col])
assert (named_pairs.matched_B_in_A, named_pairs.not_evaluable_B_in_A, named_pairs.evaluable_B_in_A) == (1, 1, 1)
print('ok')

# --- boundary_count_change: the count at one shared cutoff (and at half and double it) against the track's own calls,
# and domain number and size (spans between consecutive boundaries on one chromosome, at the shared cutoff when one is
# given, else at the own calls). Minima (bins with a strength) at 1 and 58 are not evaluable; the track's own cutoff
# called 1, 10, 20, 40 and 48
minima = {1: 0.9, 10: 0.45, 20: 0.85, 30: 0.25, 35: 0.1, 40: 1.0, 48: 0.3, 58: 0.5}
own = {1, 10, 20, 40, 48}
write(root / 'count.tsv', np.zeros(n), own)
counted = pd.read_csv(root / 'count.tsv', sep='\t')
counted['boundary_strength'] = [minima.get(i, np.nan) for i in range(n)]
counted.to_csv(root / 'count.tsv', sep='\t', index=False)
cut = 0.4
cnt = job(root / 'count', 'boundary_count.py', {'track': str(root / 'count.tsv')},
          parameters('boundary_count_change', window=W * BIN, shared_cutoff=cut))
c = result_table(cnt, 'counts').iloc[0]
evaluable_minima = {i: v for i, v in minima.items() if 3 <= i < n - 3}
by_hand = {x: sum(v >= x for v in evaluable_minima.values()) for x in (cut / 2, cut, 2 * cut)}
assert by_hand == {0.2: 5, 0.4: 3, 0.8: 2}, by_hand
assert c.n_boundaries_shared_cutoff == by_hand[cut] and c.n_minima_evaluable == len(evaluable_minima) == 6, c
assert c.n_called_raw == 5 and c.n_called_evaluable == 4 and c.n_boundaries == 5, c      # calls=all counts the own calls
by_cut = result_table(cnt, 'by_cutoff')
assert list(by_cut.shared_cutoff) == [0.2, 0.4, 0.8], by_cut
assert list(by_cut.n_boundaries_shared_cutoff) == [5, 3, 2] and (by_cut.n_minima_evaluable == 6).all(), by_cut
assert (root / 'count' / 'out' / 'by_cutoff.tsv').read_text().splitlines()[1].startswith('0.2\t5\t'), 'cutoff digits'
# the domains at the shared cutoff: the evaluable minima at or above 0.4 are 10, 20 and 40 (spans 10 and 20 bins)
assert c.n_domains == 2 and np.isclose(c.median_domain_kb, 15 * BIN / 1e3) and c.domains_from == 'shared_cutoff 0.4', c
# the domains at each cutoff the call passed: 0.2 keeps 10, 20, 30, 40, 48 (spans 10, 10, 10, 8 bins), 0.4 keeps 10, 20,
# 40 (10, 20: the row of counts.tsv), 0.8 keeps 20, 40 (one span of 20 bins)
assert list(by_cut.n_domains) == [4, 2, 1] and np.allclose(by_cut.median_domain_kb, [10 * BIN / 1e3, 15 * BIN / 1e3,
                                                                                    20 * BIN / 1e3]), by_cut
assert by_cut.median_domain_kb_why_empty.isna().all() and c.median_domain_kb_why_empty != c.median_domain_kb_why_empty, c
# a cutoff no two boundaries of a chromosome clear: no domain, the size empty with the reason (0.25 keeps 10, 20, 30,
# 40, 48; 0.5 keeps 20 and 40; 1.0 only 40)
one = result_table(job(root / 'count-one', 'boundary_count.py', {'track': str(root / 'count.tsv')},
                       parameters('boundary_count_change', window=W * BIN, shared_cutoff=0.5)), 'by_cutoff')
assert list(one.n_domains) == [4, 1, 0] and np.isnan(one.median_domain_kb.iloc[2]), one
assert one.median_domain_kb_why_empty.iloc[2].startswith('no chromosome has two boundaries'), one
none = job(root / 'count-none', 'boundary_count.py', {'track': str(root / 'count.tsv')},
           parameters('boundary_count_change', window=W * BIN))
c = result_table(none, 'counts').iloc[0]
assert np.isnan(c.n_boundaries_shared_cutoff) and result_table(none, 'by_cutoff').empty
assert c.n_domains == 4 and np.isclose(c.median_domain_kb, 9.5 * BIN / 1e3), c       # own calls: spans 9, 10, 20, 8 bins
assert c.domains_from.startswith("the track's own calls"), c
zero = job(root / 'count-zero', 'boundary_count.py', {'track': str(root / 'count.tsv')},
           parameters('boundary_count_change', window=W * BIN, shared_cutoff=0))
z = result_table(zero, 'by_cutoff')
assert list(z.shared_cutoff) == [0] and list(z.n_boundaries_shared_cutoff) == [6], z     # at 0 the three cutoffs are one
# a crane_delta track holds strengths only on the bins it called (delta scale): it is not counted at a shared cutoff
# (0.05, 0.1 and 0.2 all empty, with the reason); its own calls are counted
crane = pd.read_csv(root / 'count.tsv', sep='\t')
crane['boundary_strength'] = [0.15 if i in own else np.nan for i in range(n)]
crane['threshold_rule'] = 'crane_delta'
crane.to_csv(root / 'crane.tsv', sep='\t', index=False)
cr = job(root / 'count-crane', 'boundary_count.py', {'track': str(root / 'crane.tsv')},
         parameters('boundary_count_change', window=W * BIN, shared_cutoff=0.1))
c, by_cut = result_table(cr, 'counts').iloc[0], result_table(cr, 'by_cutoff')
assert np.isnan(c.n_boundaries_shared_cutoff) and np.isnan(c.n_minima_evaluable), c
assert c.n_boundaries_shared_cutoff_why_empty.startswith('the track was called by crane_delta'), c
assert list(by_cut.shared_cutoff) == [0.05, 0.1, 0.2] and by_cut.n_boundaries_shared_cutoff.isna().all(), by_cut
assert by_cut.n_boundaries_shared_cutoff_why_empty.str.startswith('the track was called by crane_delta').all(), by_cut
assert c.n_called_raw == 5 and c.n_called_evaluable == 4 and c.n_domains == 4, c        # own calls, own domains
assert by_cut.n_domains.isna().all() and by_cut.median_domain_kb_why_empty.str.startswith('the track was called').all()
print('ok')

# --- the floor sentence: conditions whose local dips differ by less than their floors do are named
from boundary_depth import close_pairs
# L and S: dips 0.002 apart, floors 0.003 apart (the order may be the floor's); S and G: dips 0.01 apart, floors equal
f = pd.DataFrame({'condition': ['L', 'S', 'G', 'F'], 'dip': [0.043, 0.045, 0.055, 0.73],
                  'floor': [0.018, 0.015, 0.015, 0.033]})
said = close_pairs(f, 'dip', 'floor')
assert said.startswith('; their dips differ by less than their floors do') and 'L and S (0.043, 0.045)' in said, said
assert 'G' not in said and 'F' not in said, said
assert close_pairs(f.iloc[1:], 'dip', 'floor') == ''

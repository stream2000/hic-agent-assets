"""loop_recovery per loop, how many came back (shares.tsv): planted loops on six
chromosomes, 16 per chromosome that rise from vehicle (1) to stim (2) and 4 that fall (2 to 1.5), the rising ones at kd
with a known recovery r = (kd - stim) / (vehicle - stim) of -0.2, 0.2, 0.6 and 1.2 (2, 4, 6 and 4 loops). With
reference vehicle and treated stim the set rose, so the loops that rose are the ones evaluated: back toward vehicle at
all (r > 0) 14, at least half way 10, all the way 4 of the 16 per chromosome, over every loop of the set (20 per
chromosome). Called the other way round (reference stim, treated vehicle) the same loops are evaluated, each with 1 - r. Every
chromosome holds the same loops, so each interval is the estimate itself. loop_set= reads one class of a classes call
(values.tsv's classes column): the rows whose classes hold it, as a call on the table cut by hand. Its selection is
the class's own (selected_on_wide, unknown beside a direction: stim high, veh low), not the whole set's (none): the
gate names veh and stim and the Choices line says unknown; a table with no selected_on is unknown throughout. A
per-sample summary carrying loop_strength's count columns keeps that gate, judged again over the samples read; one
without them says unknown, per sample."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
R = [-0.2] * 2 + [0.2] * 4 + [0.6] * 6 + [1.2] * 4
rows = []
for c in range(6):
    plan = [(1.0, 2.0, 2.0 - r) for r in R] + [(2.0, 1.5, 1.7)] * 4
    for k, (veh, stim, kd) in enumerate(plan):
        for smp, level in (('veh', veh), ('stim', stim), ('kd', kd)):
            e = 10.0
            rows.append(dict(feature_id=f'L{c}_{k}', chrom1=f'chr{c + 1}', start1=k * 10_000, end1=k * 10_000 + 5_000,
                             chrom2=f'chr{c + 1}', start2=k * 10_000 + 200_000, end2=k * 10_000 + 205_000, sample=smp,
                             condition={'veh': 'vehicle', 'stim': 'stim', 'kd': 'kd'}[smp], center_oe=level,
                             center_obs=level * e, center_exp=e))
pd.DataFrame(rows).to_csv(root / 'values.tsv', sep='\t', index=False)


def call(name, ref, treated):
    res = job(root / name, 'loop_recovery.py', {'values': str(root / 'values.tsv')},
              parameters('loop_recovery', reference=ref, treated=treated, recovery=['kd'], tail_fraction=None))
    return res, pd.read_csv(res['tables']['shares'], sep='\t').set_index('back')


for name, ref, treated, want in (('gain', 'vehicle', 'stim', {'at all': 14, 'at least half way': 10, 'all the way': 4}),
                                 ('turned', 'stim', 'vehicle', {'at all': 12, 'at least half way': 6, 'all the way': 2})):
    res, sh = call(name, ref, treated)
    for back, n in want.items():
        row = sh.loc[back]
        assert row.n_back == 6 * n and row.n_loops == 120, (name, row)
        assert np.isclose(row.share_of_loops, 6 * n / 120), (name, row)
        assert np.isclose(row.share_of_loops_block_low, 6 * n / 120) and np.isclose(row.share_of_loops_block_high,
                                                                                    6 * n / 120), row
    assert 'on_these_data' not in res['facts'] and 'share_of_moved' not in sh.columns, res['facts']
    if name == 'gain':
        # three states, not a fold: a loop 1 -> 2 -> 1.4 came back 60 % of its gain, though kd is only 1.43 times below
        # stim (no 2-fold fall); it counts at least half way
        rec = pd.read_csv(res['tables']['recovery'], sep='\t').set_index('feature_id')
        assert np.isclose(rec.loc['L0_6', 'recovery'], 0.6) and np.isclose(rec.loc['L0_6', 'value'], 1.4), rec.loc['L0_6']
    way = 'rose' if name == 'gain' else 'fell'
    assert res['facts']['per_loop']['n_ranked'] == 96 and res['facts']['per_loop']['set_moved'] == way, res['facts']
# loop_set= reads one class (classes 'right;wide' on chr4-chr6): the same tables as a call on those rows alone
values = pd.DataFrame(rows)
right = ~values.chrom1.isin(['chr1', 'chr2', 'chr3'])
values.assign(classes=np.where(right, 'right;wide', 'left'), selected_on='',
              selected_on_wide=np.where(right, 'unknown;stim;veh:low', '')).to_csv(root / 'classed.tsv', sep='\t',
                                                                                  index=False)
values[values.chrom1.isin(['chr4', 'chr5', 'chr6'])].to_csv(root / 'right.tsv', sep='\t', index=False)
kw = dict(reference='vehicle', treated='stim', recovery=['kd'], tail_fraction=None)
cls = job(root / 'class', 'loop_recovery.py', {'values': str(root / 'classed.tsv')}, parameters('loop_recovery', **kw, loop_set='wide'))
cut = job(root / 'cut', 'loop_recovery.py', {'values': str(root / 'right.tsv')}, parameters('loop_recovery', **kw))
for table in ('range', 'shares'):
    a, b = (pd.read_csv(r['tables'][table], sep='\t').drop(columns='selected_on_read_mixed', errors='ignore')
            for r in (cls, cut))
    assert a.equals(b), (table, a, b)
# the class's gate holds (selected on veh and stim): the fraction leaves the main reading, its row says why, and it is
# beside on the maps that selected the set; range.tsv marks its rows. The cut table (unknown only) keeps the main reading
cs, us = (pd.read_csv(r['tables']['summary'], sep='\t').set_index('sample') for r in (cls, cut))
assert cs.recovered_fraction.isna().all() and (cs.recovered_fraction_why_empty.str.contains('mixes the selection')).all(), cs
assert np.allclose(cs.recovered_fraction_on_selecting_maps, us.recovered_fraction.loc[cs.index]), (cs, us)
assert 'recovered_fraction_on_selecting_maps' not in us and us.recovered_fraction.notna().all(), us
assert pd.read_csv(cls['tables']['range'], sep='\t').selected_on_read_mixed.tolist() == [1]
assert pd.read_csv(cut['tables']['range'], sep='\t').selected_on_read_mixed.tolist() == [0]
# a set selected on the reference maps only (veh: its own calls): the gate holds, the main reading is left empty, and
# the gate's text says the set reads clean between stim and kd
values.assign(selected_on='veh').to_csv(root / 'veh_calls.tsv', sep='\t', index=False)
veh = job(root / 'veh_calls', 'loop_recovery.py', {'values': str(root / 'veh_calls.tsv')}, parameters('loop_recovery', **kw))
vs = pd.read_csv(veh['tables']['summary'], sep='\t').set_index('sample')
assert vs.recovered_fraction.isna().all() and vs.recovered_fraction_on_selecting_maps.notna().all(), vs
assert vs.loc['veh', 'selected_on_said'] in [f'veh: high on 120 of 120 loops; the set was not selected on {a} or {b}: '
                                             'its change between them is read without that selection'
                                             for a, b in (('stim', 'kd'), ('kd', 'stim'))], vs.selected_on_said
assert vs.loc['kd', 'selected_on_said'] == 'kd: none of 120 loops', vs.selected_on_said
assert pd.read_csv(cls['tables']['shares'], sep='\t').set_index('back').loc['at all', 'n_loops'] == 60
gate = pd.read_csv(cls['tables']['summary'], sep='\t').set_index('sample')
assert gate.selected_on_read_mixed.to_dict() == {'veh': 1, 'stim': 1, 'kd': 0}, gate
assert cls['facts']['choices']['selected_on']['chosen'] == {'unknown': 60}, cls['facts']
assert cut['facts']['choices']['selected_on']['chosen'] == {'unknown': 60} and cut['facts']['selected_on_from'] == 'unknown'
# per sample: the class call's summary as the input (value as center_oe) keeps its gate; without the count columns,
# unknown per sample and what is missing
per = gate.reset_index().rename(columns={'value': 'center_oe'})
for name, table in (('per_sample', per), ('per_sample_bare', per.drop(columns=[c for c in per if 'selected' in c]))):
    table.to_csv(root / f'{name}.tsv', sep='\t', index=False)
    res = job(root / name, 'loop_recovery.py', {'values': str(root / f'{name}.tsv')}, parameters('loop_recovery', **kw))
    got = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')
    if name == 'per_sample':
        assert got.selected_on_read_mixed.to_dict() == gate.selected_on_read_mixed.to_dict(), got
        assert res['facts']['choices']['selected_on']['chosen'] == {'unknown': 60}, res['facts']
    else:
        ch = res['facts']['choices']['selected_on']
        assert ch['chosen'] == {'unknown': 3} and ch['unit'] == 'samples' and 'n_selected_high' in ch['means'], ch

# uneven union of callers' own sets: separate B-D, V-D, and V vs B / overshoot readings, no Validity problem
import yaml
from hicrun import result as rs
SET = Path(__file__).resolve().parents[2]
rec_spec = yaml.safe_load((SET / 'measures' / 'loop_recovery.yaml').read_text())
assert not any('selected loop set' in p_item['object'] for p_item in rec_spec.get('problems', [])), rec_spec.get('problems')


def make_union_values(plan_by_group, extra_conds=()):
    """Build per-loop values.tsv across 6 chromosomes: list of (n_per_chrom, selected_on, (ref, trt, rec, *extras))."""
    out_rows = []
    idx = 0
    cols = [('ref1', 'B'), ('trt1', 'D'), ('rec1', 'V')] + list(extra_conds)
    for n_per, sel, vals in plan_by_group:
        for _ in range(n_per):
            idx += 1
            for c in range(6):
                for (smp, cond), val in zip(cols, vals):
                    e = 10.0
                    out_rows.append(dict(feature_id=f'U{c}_{idx}', chrom1=f'chr{c + 1}', start1=idx * 10_000,
                                         end1=idx * 10_000 + 5_000, chrom2=f'chr{c + 1}', start2=idx * 10_000 + 200_000,
                                         end2=idx * 10_000 + 205_000, sample=smp, condition=cond, center_oe=val,
                                         center_obs=val * e, center_exp=e, selected_on=sel))
    return pd.DataFrame(out_rows)


ukw = dict(reference='B', treated='D', recovery=['V'], tail_fraction=None)

# 1. Agreement across all callers' own sets (even though selection shares are uneven: ref 60%, trt 20%, rec 80%)
agree_df = make_union_values([
    (2, 'ref1;trt1;rec1', (2.6, 1.4, 2.0)),   # partial recovery (rf = 0.5)
    (4, 'ref1;rec1', (3.0, 1.0, 2.2)),         # partial recovery (rf = 0.6)
    (2, 'rec1', (2.4, 1.2, 1.8)),              # partial recovery (rf = 0.5)
    (2, 'ref1', (2.8, 1.2, 2.0)),              # partial recovery (rf = 0.5)
])
agree_df.to_csv(root / 'union_agree.tsv', sep='\t', index=False)
ag = job(root / 'union_agree', 'loop_recovery.py', {'values': str(root / 'union_agree.tsv')}, parameters('loop_recovery', **ukw))
ag_s = pd.read_csv(ag['tables']['summary'], sep='\t')
ag_r = pd.read_csv(ag['tables']['range'], sep='\t')
ag_b = pd.read_csv(ag['tables']['by_set'], sep='\t').set_index('loop_set')
assert (ag_s.selected_on_read_mixed == 0).all() and 'by_set_direction_differs' not in ag_s.columns, ag_s
assert ag_r.loc[0, 'by_set_treatment_state'] == 'agree' and ag_r.loc[0, 'by_set_recovery_state'] == 'agree', ag_r
assert ag_r.loc[0, 'by_set_reference_level_state'] == 'agree (below the reference level)', ag_r
assert ag_r.loc[0, 'by_set_overshoot_state'] == 'agree (short of the reference level)', ag_r
assert set(ag_b.index) == {'all', 'ref1', 'trt1', 'rec1'}, ag_b
assert (ag_b.loc[['ref1', 'trt1', 'rec1'], 'direction_vs_union'] == 'agree').all(), ag_b
ag_gates = rs.declared_problems(rec_spec, [{k: str(v) for k, v in r.items()} for r in ag_s.to_dict('records')], parameters('loop_recovery', **ukw))
assert not ag_gates, ag_gates
assert any('union selection per map' in x for x in ag['facts'].get('on_these_data', [])), ag['facts']
ag_ref_line = ag['facts']['on_these_data'][3]
assert ('V agree (below the reference level; short of the reference level; V - B: ' in ag_ref_line
        and 'union -0.72' in ag_ref_line and 'ref1 -0.75' in ag_ref_line and 'rec1 -0.7' in ag_ref_line), ag_ref_line
assert 'fraction ' not in ag_ref_line and '0.5' not in ag_ref_line and '0.6' not in ag_ref_line, ag_ref_line

# 2. Q03-like 180m reversal on B-D: trt1's own loops rise on D while ref1/rec1 fall, V-D rises on all sets, V > B on ref/rec/all.
#    No Validity problem; trt1 leaves recovered_fraction and overshoot empty; three state rows name conditions instead of B/D/V.
dis_df = make_union_values([
    (1, 'trt1', (2.0, 3.0, 3.5)),              # D-B = +1.0 (opposite to union), V-D = +0.5 -> no rf/overshoot reading
    (5, 'ref1;rec1', (2.5, 1.1, 3.0)),         # D-B = -1.4, V-D = +1.9, rf = 1.357 (>1)
    (4, 'rec1', (2.2, 1.0, 2.9)),              # D-B = -1.2, V-D = +1.9, rf = 1.583 (>1)
])
dis_df.to_csv(root / 'union_disagree.tsv', sep='\t', index=False)
dg = job(root / 'union_disagree', 'loop_recovery.py', {'values': str(root / 'union_disagree.tsv')}, parameters('loop_recovery', **ukw))
dg_s = pd.read_csv(dg['tables']['summary'], sep='\t')
dg_r = pd.read_csv(dg['tables']['range'], sep='\t')
dg_b = pd.read_csv(dg['tables']['by_set'], sep='\t').set_index('loop_set')
assert (dg_s.selected_on_read_mixed == 0).all() and 'by_set_direction_differs' not in dg_s.columns, dg_s
assert dg_s.recovered_fraction.notna().all(), dg_s
assert dg_r.loc[0, 'by_set_treatment_state'] == 'depends on the selected set', dg_r
assert dg_r.loc[0, 'by_set_recovery_state'] == 'agree', dg_r
assert dg_r.loc[0, 'by_set_reference_level_state'] == 'agree (above the reference level)', dg_r
assert dg_r.loc[0, 'by_set_overshoot_state'] == 'agree (overshoot: past the reference level)', dg_r
assert dg_b.loc['trt1', 'direction_vs_union'] == 'differs' and pd.isna(dg_b.loc['trt1', 'recovered_fraction']), dg_b
assert pd.isna(dg_b.loc['trt1', 'recovered_fraction_block_low']) and pd.isna(dg_b.loc['trt1', 'recovered_fraction_block_high']), dg_b
assert dg_b.loc['trt1', 'vs_reference_direction'] == 'above the reference level', dg_b
why_trt = str(dg_b.loc['trt1', 'recovered_fraction_why_empty'])
assert 'D - B' in why_trt and 'V - D' in why_trt and 'these loops did not fall on D' in why_trt and 'recovered_fraction has no reading here' in why_trt, why_trt
assert dg_b.loc['ref1', 'recovered_fraction'] > 1 and dg_b.loc['ref1', 'overshoot'] == 'overshoot: past the reference level', dg_b
assert dg_b.loc['rec1', 'recovered_fraction'] > 1 and dg_b.loc['rec1', 'overshoot'] == 'overshoot: past the reference level', dg_b
dg_gates = rs.declared_problems(rec_spec, [{k: str(v) for k, v in r.items()} for r in dg_s.to_dict('records')], parameters('loop_recovery', **ukw))
assert not dg_gates, dg_gates
state_lines = dg['facts'].get('on_these_data', [])
assert len(state_lines) == 4, state_lines  # shares line + 3 state rows (treatment, recovery, reference level)
assert state_lines[1].startswith('treatment (D vs B') and 'loops present before treatment' in state_lines[1] and 'loops called after treatment' in state_lines[1], state_lines[1]
assert state_lines[2].startswith('recovery (V vs D'), state_lines[2]
assert state_lines[3].startswith('reference level (V vs B'), state_lines[3]
assert ('V agree (above the reference level; overshoot: past the reference level; V - B: ' in state_lines[3]
        and 'union +0.68' in state_lines[3] and 'ref1 +0.5' in state_lines[3] and 'rec1 +0.589' in state_lines[3]), state_lines[3]
assert '1.36' not in state_lines[3] and '1.58' not in state_lines[3] and 'fraction ' not in state_lines[3], state_lines[3]

# 2b. Q03 20 min caller row (C1 item 1): rec1's own loops rose on D (B=2.922, D=3.578, V=4.727) while union & ref1 fell
#     and stayed below B. rec1 has NO readable fraction and MUST NOT be called "overshoot"; raw V-B says "above the
#     reference level" beside "these loops did not fall on Auxin_6h".
q03_20m_rows = []
for n_per, sel, (b, d, v) in [
    (6, 'unt1', (2.568, 1.163, 1.362)),
    (2, 'aux1', (2.613, 3.352, 4.056)),
    (2, 'w20', (2.922, 3.578, 4.727)),
]:
    for idx in range(n_per):
        for c in range(6):
            for smp, cond, val in (('unt1', 'Untreated', b), ('aux1', 'Auxin_6h', d), ('w20', 'Washout_20m', v)):
                q03_20m_rows.append(dict(feature_id=f'Q{sel}_{c}_{idx}', chrom1=f'chr{c + 1}', start1=idx * 10_000,
                                         end1=idx * 10_000 + 5_000, chrom2=f'chr{c + 1}', start2=idx * 10_000 + 200_000,
                                         end2=idx * 10_000 + 205_000, sample=smp, condition=cond, center_oe=val,
                                         center_obs=val * 10.0, center_exp=10.0, selected_on=sel))
pd.DataFrame(q03_20m_rows).to_csv(root / 'q03_20m.tsv', sep='\t', index=False)
q20 = job(root / 'q03_20m', 'loop_recovery.py', {'values': str(root / 'q03_20m.tsv')},
          parameters('loop_recovery', reference='Untreated', treated='Auxin_6h', recovery=['Washout_20m'], tail_fraction=None))
q20_r = pd.read_csv(q20['tables']['range'], sep='\t')
q20_b = pd.read_csv(q20['tables']['by_set'], sep='\t').set_index('loop_set')
assert pd.isna(q20_b.loc['w20', 'recovered_fraction']) and pd.isna(q20_b.loc['w20', 'overshoot']), q20_b.loc['w20']
assert q20_b.loc['w20', 'vs_reference_direction'] == 'above the reference level', q20_b.loc['w20']
assert q20_r.loc[0, 'by_set_reference_level_state'] == 'depends on the selected set', q20_r
assert q20_r.loc[0, 'by_set_overshoot_state'] == 'not available', q20_r
q20_lines = q20['facts']['on_these_data']
assert len(q20_lines) == 4, q20_lines
assert 'above the reference level on w20 (+1.8; these loops did not fall on Auxin_6h, no fraction reading)' in q20_lines[3], q20_lines[3]
assert 'below the reference level on union (' in q20_lines[3] and 'below the reference level on unt1 (-1.21; short of the reference level)' in q20_lines[3], q20_lines[3]
assert '0.141' not in q20_lines[3] and '; fraction ' not in q20_lines[3] and 'overshoot' not in q20_lines[3], q20_lines[3]
assert 'B-D' not in ' '.join(q20_lines) and 'V-D' not in ' '.join(q20_lines) and 'V-B' not in ' '.join(q20_lines), q20_lines

# 2b2. Raw agreement with one set having no readable fraction: all compared sets print raw V - B once,
#      no fractions repeated, and the non-falling set explains why no fraction is read.
raw_ag_df = make_union_values([
    (5, 'ref1', (2.5, 1.1, 3.0)),              # D-B = -1.4, V-B = +0.5 (readable overshoot)
    (2, 'trt1', (2.0, 3.0, 3.5)),              # D-B = +1.0 (not compared in ref level)
    (3, 'rec1', (2.0, 2.5, 3.2)),              # D-B = +0.5 (did not fall), V-B = +1.2 (still above B)
])
raw_ag_df.to_csv(root / 'raw_agree_no_rf.tsv', sep='\t', index=False)
rag = job(root / 'raw_agree_no_rf', 'loop_recovery.py', {'values': str(root / 'raw_agree_no_rf.tsv')}, parameters('loop_recovery', **ukw))
rag_ref = rag['facts']['on_these_data'][3]
assert ('V raw level agree (above the reference level; V - B: ' in rag_ref
        and 'union ' in rag_ref and 'ref1 +0.5' in rag_ref and 'rec1 +1.2' in rag_ref), rag_ref
assert 'fraction/overshoot not available (rec1 (these loops did not fall on D, no fraction reading))' in rag_ref, rag_ref
assert rag_ref.count('rec1') == 2 and rag_ref.count('+1.2') == 1 and 'fraction 1.' not in rag_ref, rag_ref

# 2c. Treatment-rise case (C1 item 2): treatment raises strength (B=1.0 -> D=2.0); at V=1.4 (rf=0.6 < 1), V is ABOVE B
#     while the fraction is SHORT OF the reference level (never "below reference"!). At V=0.7 (rf=1.3 > 1), V is BELOW B
#     and fraction is "overshoot: past the reference level".
rise_df = make_union_values([
    (4, 'ref1', (1.0, 2.0, 1.4, 0.7)),
    (3, 'trt1', (1.0, 2.2, 1.5, 0.8)),
    (3, 'rec1', (1.0, 1.8, 1.3, 0.6)),
    (2, 'rec2', (1.0, 2.0, 1.4, 0.7)),
], extra_conds=[('rec2', 'V_over')])
rise_df.to_csv(root / 'union_rise.tsv', sep='\t', index=False)
rg = job(root / 'union_rise', 'loop_recovery.py', {'values': str(root / 'union_rise.tsv')},
         parameters('loop_recovery', reference='B', treated='D', recovery=['V', 'V_over'], tail_fraction=None))
rg_r = pd.read_csv(rg['tables']['range'], sep='\t').set_index('recovery_condition')
rg_b = pd.read_csv(rg['tables']['by_set'], sep='\t').set_index(['loop_set', 'recovery_condition'])
assert rg_r.loc['V', 'by_set_treatment_state'] == 'agree' and rg_r.loc['V', 'by_set_recovery_state'] == 'agree', rg_r
assert rg_r.loc['V', 'by_set_reference_level_state'] == 'agree (above the reference level)', rg_r
assert rg_r.loc['V', 'by_set_overshoot_state'] == 'agree (short of the reference level)', rg_r
assert rg_b.loc[('all', 'V'), 'vs_reference_direction'] == 'above the reference level', rg_b.loc[('all', 'V')]
assert rg_b.loc[('all', 'V'), 'overshoot'] == 'short of the reference level (<1)', rg_b.loc[('all', 'V')]
assert rg_r.loc['V_over', 'by_set_reference_level_state'] == 'agree (below the reference level)', rg_r
assert rg_r.loc['V_over', 'by_set_overshoot_state'] == 'agree (overshoot: past the reference level)', rg_r
rg_ref_line = rg['facts']['on_these_data'][3]
assert ('V agree (above the reference level; short of the reference level; V - B: ' in rg_ref_line
        and 'ref1 +0.4' in rg_ref_line and 'rec1 +0.3' in rg_ref_line), rg_ref_line
assert ('V_over agree (below the reference level; overshoot: past the reference level; V_over - B: ' in rg_ref_line
        and 'ref1 -0.3' in rg_ref_line and 'rec2 -0.3' in rg_ref_line), rg_ref_line
assert 'fraction ' not in rg_ref_line and '1.3' not in rg_ref_line, rg_ref_line

# 3. Same case checked via per-sample summary + by_set input (both legacy own_calls=1 and explicit set_kind/caller_condition)
ls_summary = dg_s[['sample', 'condition', 'value', 'n_selected_high', 'n_selected_low', 'n_selected_on_read',
                   'n_selected_unknown']].rename(columns={'value': 'center_oe'}).assign(n_eligible=60)
ls_summary.to_csv(root / 'ls_summary.tsv', sep='\t', index=False)
ls_by_set_rows = []
for ls_name in ('all', 'ref1', 'trt1', 'rec1'):
    fids = dis_df['feature_id'].unique() if ls_name == 'all' else dis_df.loc[dis_df.selected_on.str.contains(ls_name), 'feature_id'].unique()
    sub = dis_df[dis_df.feature_id.isin(fids)]
    c_cond = '' if ls_name == 'all' else sub.loc[sub['sample'] == ls_name, 'condition'].iloc[0]
    for smp, g in sub.groupby('sample', sort=False):
        ls_by_set_rows.append(dict(loop_set=ls_name, set_kind='all' if ls_name == 'all' else 'caller',
                                   caller_condition=c_cond, sample=smp, condition=g['condition'].iloc[0],
                                   n_loops=len(fids), center_oe=float(g['center_obs'].sum() / g['center_exp'].sum()),
                                   own_calls=int(smp == ls_name)))
pd.DataFrame(ls_by_set_rows).to_csv(root / 'ls_by_set.tsv', sep='\t', index=False)
dg2 = job(root / 'union_disagree_byset', 'loop_recovery.py',
          {'values': str(root / 'ls_summary.tsv'), 'by_set': str(root / 'ls_by_set.tsv')},
          parameters('loop_recovery', **ukw))
dg2_r = pd.read_csv(dg2['tables']['range'], sep='\t')
dg2_b = pd.read_csv(dg2['tables']['by_set'], sep='\t').set_index('loop_set')
assert dg2_r.loc[0, 'by_set_treatment_state'] == 'depends on the selected set', dg2_r
assert dg2_r.loc[0, 'by_set_recovery_state'] == 'agree', dg2_r
assert dg2_r.loc[0, 'by_set_reference_level_state'] == 'agree (above the reference level)', dg2_r
assert dg2_r.loc[0, 'by_set_overshoot_state'] == 'agree (overshoot: past the reference level)', dg2_r
assert np.allclose(dg2_b['recovered_fraction'], dg_b.loc[dg2_b.index, 'recovered_fraction'], equal_nan=True), (dg2_b, dg_b)
assert pd.isna(dg2_b.loc['trt1', 'recovered_fraction']) and 'recovered_fraction has no reading here' in str(dg2_b.loc['trt1', 'recovered_fraction_why_empty'])

# 4. Selection-driven overshoot: B-D agrees, V-D agrees, overshoot depends on set (ref1 < 1 while rec1 > 1); no Validity problem
ov_df = make_union_values([
    (3, 'ref1;trt1', (3.0, 1.0, 2.2)),         # rf = 0.6 (short of reference)
    (7, 'rec1', (2.0, 1.0, 2.5)),              # rf = 1.5 (overshoot: past the reference level)
])
ov_df.to_csv(root / 'union_overshoot.tsv', sep='\t', index=False)
ov = job(root / 'union_overshoot', 'loop_recovery.py', {'values': str(root / 'union_overshoot.tsv')}, parameters('loop_recovery', **ukw))
ov_s = pd.read_csv(ov['tables']['summary'], sep='\t')
ov_r = pd.read_csv(ov['tables']['range'], sep='\t')
assert ov_r.loc[0, 'by_set_treatment_state'] == 'agree' and ov_r.loc[0, 'by_set_recovery_state'] == 'agree', ov_r
assert ov_r.loc[0, 'by_set_reference_level_state'] == 'depends on the selected set', ov_r
assert ov_r.loc[0, 'by_set_overshoot_state'] == 'depends on the selected set', ov_r
assert not rs.declared_problems(rec_spec, [{k: str(v) for k, v in r.items()} for r in ov_s.to_dict('records')], parameters('loop_recovery', **ukw))

# 5. Unanimous ties (rf == 0 and rf == 1) agree; unavailable caller set gives 'not available' (never dropped)
from _loops import by_set_recovery_directions
tie0 = make_union_values([(3, 'ref1', (3.0, 1.0, 1.0)), (3, 'trt1', (2.5, 1.5, 1.5)), (3, 'rec1', (2.8, 1.2, 1.2))])
tie0.to_csv(root / 'union_tie0.tsv', sep='\t', index=False)
t0 = job(root / 'union_tie0', 'loop_recovery.py', {'values': str(root / 'union_tie0.tsv')}, parameters('loop_recovery', **ukw))
t0_r = pd.read_csv(t0['tables']['range'], sep='\t')
assert t0_r.loc[0, 'by_set_treatment_state'] == 'agree' and t0_r.loc[0, 'by_set_recovery_state'] == 'agree', t0_r
assert t0_r.loc[0, 'by_set_reference_level_state'] == 'agree (below the reference level)', t0_r
assert t0_r.loc[0, 'by_set_overshoot_state'] == 'agree (short of the reference level)', t0_r
tie1 = make_union_values([(3, 'ref1', (3.0, 1.0, 3.0)), (3, 'trt1', (2.5, 1.5, 2.5)), (3, 'rec1', (2.8, 1.2, 2.8))])
tie1.to_csv(root / 'union_tie1.tsv', sep='\t', index=False)
t1 = job(root / 'union_tie1', 'loop_recovery.py', {'values': str(root / 'union_tie1.tsv')}, parameters('loop_recovery', **ukw))
t1_r = pd.read_csv(t1['tables']['range'], sep='\t')
assert t1_r.loc[0, 'by_set_treatment_state'] == 'agree' and t1_r.loc[0, 'by_set_recovery_state'] == 'agree', t1_r
assert t1_r.loc[0, 'by_set_reference_level_state'] == 'agree (at the reference level)', t1_r
assert t1_r.loc[0, 'by_set_overshoot_state'] == 'agree (at the reference level (1))', t1_r
# unavailable caller set -> 'not available'
na_bs = pd.read_csv(ag['tables']['by_set'], sep='\t')
na_bs.loc[na_bs['loop_set'] == 'trt1', ['reference_value', 'treated_value', 'recovery_value', 'denominator', 'recovered_fraction']] = np.nan
_, t_na, r_na, rl_na, o_na, lines_na = by_set_recovery_directions(
    na_bs[['loop_set', 'caller_condition', 'n_loops', 'share_of_union',
           'recovery_condition', 'reference_value', 'treated_value',
           'recovery_value', 'denominator', 'recovered_fraction',
           'recovered_fraction_block_low', 'recovered_fraction_block_high']],
    'B', 'D', ['V'])
assert t_na == 'not available' and r_na['V'] == 'not available', (t_na, r_na)
assert rl_na['V'] == 'agree (below the reference level)' and o_na['V'] == 'agree (short of the reference level)', (rl_na, o_na)
assert any('not available' in x for x in lines_na), lines_na

# 6. Other time point's calls stay in by_set.tsv outside each comparison's state (D1a):
#    V2's own set has opposite B-D and V-D, yet B-D (union+B/D) and V-D for V (union+D/V) still agree!
multi_df = make_union_values([
    (4, 'ref1', (3.0, 1.0, 2.0, 2.2)),
    (3, 'trt1', (2.6, 1.4, 2.0, 2.2)),
    (3, 'rec1', (2.8, 1.2, 2.0, 2.2)),
    (2, 'rec2', (1.2, 2.8, 1.5, 3.0)),         # opposite B-D and opposite V-D on rec2's set only
], extra_conds=[('rec2', 'V2')])
multi_df.to_csv(root / 'union_multi.tsv', sep='\t', index=False)
mkw = dict(reference='B', treated='D', recovery=['V', 'V2'], tail_fraction=None)
mg = job(root / 'union_multi', 'loop_recovery.py', {'values': str(root / 'union_multi.tsv')}, parameters('loop_recovery', **mkw))
mg_r = pd.read_csv(mg['tables']['range'], sep='\t').set_index('recovery_condition')
mg_b = pd.read_csv(mg['tables']['by_set'], sep='\t')
assert 'rec2' in set(mg_b['loop_set']), mg_b  # stays in across table
assert mg_r.loc['V', 'by_set_treatment_state'] == 'agree', mg_r  # rec2 outside B-D state
assert mg_r.loc['V', 'by_set_recovery_state'] == 'agree', mg_r   # rec2 outside V's V-D state
assert mg_r.loc['V', 'by_set_reference_level_state'] == 'agree (below the reference level)', mg_r
assert mg_r.loc['V', 'by_set_overshoot_state'] == 'agree (short of the reference level)', mg_r  # rec2 outside V's overshoot state
assert mg_r.loc['V2', 'by_set_reference_level_state'] == 'depends on the selected set', mg_r  # rec2 has V2 > B while union/ref1 have V2 < B
assert mg_r.loc['V2', 'by_set_overshoot_state'] == 'not available', mg_r  # rec2 did not fall on D, so no overshoot reading

# 7. Class-only by_set.tsv with classes literally named after conditions/pooled suffixes is skipped (no false callers)
cls_only_bs = pd.DataFrame([
    dict(loop_set='all', set_kind='all', caller_condition='', sample=s, condition=c, n_loops=60, center_oe=v, own_calls=0)
    for s, c, v in (('ref1', 'B', 2.5), ('trt1', 'D', 1.2), ('rec1', 'V', 2.0))
] + [
    dict(loop_set=cls_name, set_kind='class', caller_condition='', sample=s, condition=c, n_loops=20, center_oe=v, own_calls=0)
    for cls_name in ('B', 'D (pooled)', 'V')
    for s, c, v in (('ref1', 'B', 2.5), ('trt1', 'D', 1.2), ('rec1', 'V', 2.0))
])
cls_only_bs.to_csv(root / 'cls_only_by_set.tsv', sep='\t', index=False)
co = job(root / 'union_cls_only', 'loop_recovery.py',
         {'values': str(root / 'ls_summary.tsv'), 'by_set': str(root / 'cls_only_by_set.tsv')},
         parameters('loop_recovery', **ukw))
assert 'by_set' not in co['tables'], co['tables']
assert 'by_set_directions' not in co['facts'], co['facts']

# 8. One known caller in by_set.tsv prints why no by-set state is given (C1 item 3)
one_caller_bs = pd.DataFrame([
    dict(loop_set='all', set_kind='all', caller_condition='', sample=s, condition=c, n_loops=60, center_oe=v, own_calls=1)
    for s, c, v in (('ref1', 'B', 2.5), ('trt1', 'D', 1.2), ('rec1', 'V', 2.0))
] + [
    dict(loop_set='ref1', set_kind='caller', caller_condition='B', sample=s, condition=c, n_loops=30, center_oe=v, own_calls=int(s == 'ref1'))
    for s, c, v in (('ref1', 'B', 2.6), ('trt1', 'D', 1.1), ('rec1', 'V', 2.1))
])
one_caller_bs.to_csv(root / 'one_caller_by_set.tsv', sep='\t', index=False)
oc = job(root / 'union_one_caller', 'loop_recovery.py',
         {'values': str(root / 'ls_summary.tsv'), 'by_set': str(root / 'one_caller_by_set.tsv')},
         parameters('loop_recovery', **ukw))
assert 'by_set' not in oc['tables'], oc['tables']
assert oc['facts']['by_set_directions']['state'] == 'not available', oc['facts']
assert any('only one caller set mapped (ref1 for B)' in x for x in oc['facts'].get('on_these_data', [])), oc['facts']
print('ok loop_recovery shares: back at all / half / all the way over every loop, one class, and by_set union readings')

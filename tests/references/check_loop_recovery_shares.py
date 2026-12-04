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
print('ok loop_recovery shares: back at all / half / all the way over every loop, both ways round; one class')

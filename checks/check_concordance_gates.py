"""e1_concordance gates and scopes, on synthetic tracks whose switches are planted:
- the libraries of one biological unit in one condition are named with their r (a unit across conditions is not) (pairs.tsv same_unit, the on_these_data line and
  by_sample within_unit), the ruler for a difference between units;
- a sample whose E1 has lost the pattern (pure noise) has Cohen's kappa of its A/B labels with the reference samples
  near 0: kappa_to_reference, an on_these_data line and the declared validity problem name it, and no other sample;
- split halves (compartment_split_half halves tables): a condition whose two halves switch the same bins (a planted
  interval) is far above the chance count (n x p1 x p2 within each reference class); one (noisy) whose halves switch
  disjoint bins is at chance (split_pairs_at_chance and the declared validity problem); one whose halves carry random
  signs against a stable reference is at chance too (marginal shares over every bin would read it twice chance); the
  counts equal the formula worked by hand;
- regions= and min_delta= read the condition-mean switching inside the intervals, outside them and over the genome,
  among every bin and among |delta E1| >= min_delta; by_interval.tsv per interval;
- without halves, regions and min_delta the call writes none of those tables and its main reading is the same;
- regions= without reference_condition and a negative min_delta are refused."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from _fixture import BIN, SET, job, parameters, result_table
from hicrun.result import declared_problems

root = Path(sys.argv[1])
rng = np.random.default_rng(3)
CHROMS, N = ('chr1', 'chr2', 'chr3'), 300


def blocks(n):
    out, sign = [], 1
    while len(out) < n:
        out += [sign] * int(rng.integers(5, 15))
        sign = -sign
    return np.array(out[:n], float)


frame = pd.DataFrame({'chrom': np.repeat(CHROMS, N), 'start': np.tile(np.arange(N), len(CHROMS)) * BIN})
frame['end'] = frame.start + BIN
signal = np.concatenate([blocks(N) for _ in CHROMS]) * rng.uniform(0.6, 1.2, len(frame))
interval = ((frame.chrom == 'chr2') & (frame.start >= 100 * BIN) & (frame.start < 160 * BIN)).to_numpy()
flipped = np.where(interval, -signal, signal)                      # treat: the interval switches
# two disjoint sets of 40 bins outside the interval: the noisy condition's halves each switch one of them
outside = np.flatnonzero(~interval)
picks = rng.choice(outside, 80, replace=False)
set1, set2 = picks[:40], picks[40:]

samples = {   # label: (condition, unit, E1, half1, half2)
    'c1N': ('ctrl', 'c1', signal + rng.normal(0, 0.1, len(frame)), signal, signal),
    'c1D': ('ctrl', 'c1', signal + rng.normal(0, 0.1, len(frame)), signal, signal),
    'c2': ('ctrl', 'c2', signal + rng.normal(0, 0.1, len(frame)), signal, signal),
    't1': ('treat', 't1', flipped + rng.normal(0, 0.1, len(frame)), flipped, flipped),
    't2': ('treat', 'c2', flipped + rng.normal(0, 0.1, len(frame)), flipped, flipped),
    'n1': ('noisy', 'n1', signal + rng.normal(0, 0.1, len(frame)),
           np.where(np.isin(np.arange(len(frame)), set1), -signal, signal),
           np.where(np.isin(np.arange(len(frame)), set2), -signal, signal)),
    'l1': ('late', 'l1', rng.normal(0, 1, len(frame)), signal, signal),
}
tracks, halves = [], []
for label, (cond, unit, e1, h1, h2) in samples.items():
    path = root / f'{label}.tsv'
    frame.assign(E1=e1).to_csv(path, sep='\t', index=False)
    tracks.append({'label': label, 'path': str(path), 'group': cond, 'unit': unit})
    hpath = root / f'{label}.halves.tsv'
    frame.assign(E1_half1=h1, E1_half2=h2).to_csv(hpath, sep='\t', index=False)
    halves.append({'label': label, 'path': str(hpath)})
bed = root / 'regions.bed'
bed.write_text(f'chr2\t{100 * BIN}\t{160 * BIN}\tplanted\nchr3\t0\t{50 * BIN}\tquiet\n')
record = yaml.safe_load((SET / 'measures' / 'e1_concordance.yaml').read_text())


def run(name, inputs=None, **params):
    return job(root / name, 'concordance.py', {'tracks': tracks, **(inputs or {})},
               parameters('e1_concordance', reference_condition='ctrl', **params))


full = run('full', {'halves': halves, 'regions': str(bed)}, min_delta=1.0)
plain = run('plain')

# the libraries of one unit, named with their r
pairs = result_table(full, 'pairs')
unit = pairs[pairs.same_unit.astype(bool)]
assert len(unit) == 2 and {tuple(sorted(x)) for x in unit[['sample_a', 'sample_b']].to_numpy()} == {('c1D', 'c1N'), ('c2', 't2')}
unit = unit[unit.condition_a == unit.condition_b]              # c2 and t2: one donor in two conditions, a paired design
assert len(unit) == 1 and {unit.iloc[0].sample_a, unit.iloc[0].sample_b} == {'c1N', 'c1D'}, unit
said = full['facts']['on_these_data']
assert any('Libraries of one biological unit' in s and 'c1N vs c1D: r 0.9' in s and 't2' not in s for s in said), said
by = result_table(full, 'by_sample').set_index('sample')
assert str(by.loc['c1N', 'within_unit']).startswith('c1N vs c1D: r 0.9') and by.loc['c1N', 'r_within_unit'] > 0.9, by.loc['c1N']

# kappa: the noise sample is gated, the others are not
assert by.loc['l1', 'kappa_to_reference'] < 0.2 and (by.drop(index='l1').kappa_to_reference.dropna() > 0.6).all(), by.kappa_to_reference
assert any(s.startswith("l1: its A/B labels agree with the ctrl samples' only") for s in said), said
assert 'kappa' in pairs and pairs.kappa.notna().all()
found = declared_problems(record, by.reset_index().to_dict('records'))
gate = [f for f in found if f['kind'] == 'validity' and 'kappa' in f['text']]
assert len(gate) == 1 and gate[0]['items'] == ['l1'], gate

# split halves against chance
split = result_table(full, 'split_switching')
t = split[(split.sample_condition == 't1') & (split.sample_reference == 'c1N')].iloc[0]
n = t.bins
n_a, n_b = (signal > 0).sum(), (signal < 0).sum()
ab, ba = ((signal > 0) & (flipped < 0)).sum(), ((signal < 0) & (flipped > 0)).sum()
assert n == len(frame) and t.n_same_way == interval.sum() and not t.at_chance, t
assert t.n_reference_A == n_a and abs(t.expected_same_way - (ab * ab / n_a + ba * ba / n_b)) < 1e-3, t
assert t.same_way_over_chance > 10, t
nul = split[split.sample_condition == 'n1']
assert len(nul) == 3 and (nul.n_same_way == 0).all() and nul.at_chance.astype(bool).all(), nul
assert (nul.expected_same_way > 0).all() and (nul.switched_half1 - 40 / n).abs().max() < 1e-4, nul
late = split[split.sample_condition == 'l1']                  # halves with no switch at all: not a noise call
assert (late.n_same_way == 0).all() and not late.at_chance.astype(bool).any(), late
assert any('l1 vs c1N on split halves' in s and 'no bin switches on both halves' in s for s in said), said
assert by.loc['n1', 'split_pairs'] == 3 and by.loc['n1', 'split_pairs_at_chance'] == 3, by.loc['n1']
assert by.loc['t1', 'split_pairs_at_chance'] == 0 and by.loc['t1', 'split_over_chance'] > 10, by.loc['t1']
gate = [f for f in found if f['kind'] == 'validity' and 'split_pairs_at_chance' in f['text']]
assert len(gate) == 1 and gate[0]['items'] == ['n1'], gate
assert any('n1 vs c1N on split halves' in s and 'at the chance level' in s for s in said), said

# halves of random signs against a stable reference: at chance within the reference class, about twice the count
# marginal shares over every bin would give
rnd = rng.choice([-1., 1.], size=(2, len(frame))) * np.abs(signal)
rpath, rhalf = root / 'r1.tsv', root / 'r1.halves.tsv'
frame.assign(E1=signal + rng.normal(0, 0.1, len(frame))).to_csv(rpath, sep='\t', index=False)
frame.assign(E1_half1=rnd[0], E1_half2=rnd[1]).to_csv(rhalf, sep='\t', index=False)
ctrl = [x for x in tracks if x['group'] == 'ctrl']
rand = job(root / 'rand', 'concordance.py',
           {'tracks': ctrl + [{'label': 'r1', 'path': str(rpath), 'group': 'rand', 'unit': 'r1'}],
            'halves': [h for h in halves if h['label'] in {x['label'] for x in ctrl}] + [{'label': 'r1', 'path': str(rhalf)}]},
           parameters('e1_concordance', reference_condition='ctrl'))
rs = result_table(rand, 'split_switching')
assert len(rs) == 3 and rs.same_way_over_chance.between(0.85, 1.15).all() and rs.at_chance.astype(bool).all(), rs
c1, c2, r = rnd[0] > 0, rnd[1] > 0, signal > 0
marginal = len(r) * (((r & ~c1).mean() * (r & ~c2).mean()) + ((~r & c1).mean() * (~r & c2).mean()))
assert rs.n_same_way.iloc[0] / marginal > 1.7, (rs.n_same_way.iloc[0], marginal)

# regions and min_delta
scoped = result_table(full, 'scoped_switching')
treat = scoped[scoped.condition == 'treat'].assign(min_delta=lambda d: d.min_delta.fillna(-1))
row = {(r.scope, r.min_delta): r for r in treat.itertuples()}
assert row['in_regions', -1].n_A_to_B + row['in_regions', -1].n_B_to_A == interval.sum(), row['in_regions', -1]
assert row['in_regions', 1.0].bins == interval.sum() and row['in_regions', 1.0].switched_share == 1.0
assert row['outside_regions', 1.0].bins == 0 and row['outside_regions', -1].n_A_to_B + row['outside_regions', -1].n_B_to_A == 0
assert row['genome', -1].bins == len(frame)
per = result_table(full, 'by_interval')
per = per[per.condition == 'treat'].set_index('name')
assert per.loc['planted', 'bins'] == interval.sum() and per.loc['planted', 'n_A_to_B'] + per.loc['planted', 'n_B_to_A'] == interval.sum()
assert per.loc['quiet', 'n_A_to_B'] + per.loc['quiet', 'n_B_to_A'] == 0 and per.loc['quiet', 'n_toward_A_min_delta'] == 0
assert full['facts']['scope']['regions'] == 2

# the default call: none of the new tables, the same main reading
assert not {'split_switching', 'scoped_switching', 'by_interval'} & set(plain['tables']), plain['tables']
assert result_table(plain, 'by_sample').split_pairs.isna().all()
pd.testing.assert_frame_equal(result_table(plain, 'consensus_switches'), result_table(full, 'consensus_switches'))

# refusals
for name, params, said_ in (('no-ref', {'reference_condition': None}, 'give reference_condition='),
                            ('neg', {'min_delta': -0.1}, 'min_delta is an absolute change')):
    try:
        job(root / name, 'concordance.py', {'tracks': tracks, 'regions': str(bed)},
            parameters('e1_concordance', **{'reference_condition': 'ctrl', **params}))
    except ValueError as exc:
        assert said_ in str(exc), exc
    else:
        raise AssertionError(f'{name} was not refused')
print('ok')

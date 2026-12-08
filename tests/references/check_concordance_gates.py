"""e1_concordance gates and scopes, on synthetic tracks whose switches are planted:
- the libraries of one biological unit in one condition are named with their r (a unit across conditions is not)
  (pairs.tsv same_unit, by_sample r_within_unit), the ruler for a difference between units;
- a sample whose E1 is pure noise shares almost nothing with the reference samples (genome E1 r near 0): the declared
  validity problem names it, and no other sample;
- split halves (compartment_split_half halves tables): a condition whose two halves switch the same bins (planted
  intervals on every chromosome) is above chance with a chromosome-block interval; one (noisy) whose halves switch
  disjoint bins is at chance (split_pairs_at_chance and the declared validity problem), and so is one whose halves carry
  random signs against a stable reference; on fewer than three chromosomes there is no call;
- regions= and min_delta= read the condition-mean switching inside the intervals, outside them and over the genome,
  among every bin and among |delta E1| >= min_delta; by_interval.tsv per interval;
- without halves, regions and min_delta the call writes none of those tables and its main reading is the same;
- regions= without reference_condition and a negative min_delta are refused;
- an X beside the autosomes goes through the same gate and state on its own bins and its own held-out strength
  (by_sample_parts): a sample whose X alone is noise is gated on X and not on the autosomes, and one X with a
  held-out strength but no interval cannot be judged."""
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
interval = ((frame.start >= 100 * BIN) & (frame.start < 160 * BIN)).to_numpy()              # on every chromosome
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
bed.write_text(''.join(f'{c}\t{100 * BIN}\t{160 * BIN}\tplanted_{c}\n' for c in CHROMS) + f'chr3\t0\t{50 * BIN}\tquiet\n')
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
by = result_table(full, 'by_sample').set_index('sample')
assert by.loc['c1N', 'r_within_unit'] > 0.9 and pd.isna(by.loc['t2', 'r_within_unit']), by.r_within_unit

# the r gate: the noise sample is gated, the others are not
found = declared_problems(record, by.reset_index().to_dict('records'))
gate = [f for f in found if f['kind'] == 'validity' and 'mean_r_to_reference' in f['text']]
assert len(gate) == 1 and gate[0]['items'] == ['l1'], gate

# split halves against chance
split = result_table(full, 'split_switching')
t = split[(split.sample_condition == 't1') & (split.sample_reference == 'c1N')].iloc[0]
assert t.n_same_way == interval.sum() and t.over_chance_low > 1 and t.at_chance == False, t  # noqa: E712
nul = split[split.sample_condition == 'n1']
assert len(nul) == 3 and nul.at_chance.astype(bool).all(), nul
late = split[split.sample_condition == 'l1']                  # halves with no switch at all: not a noise call
assert (late.n_same_way == 0).all() and not late.at_chance.astype(bool).any(), late
gate = [f for f in found if f['kind'] == 'validity' and 'split_pairs_at_chance' in f['text']]
assert len(gate) == 1 and gate[0]['items'] == ['n1'], gate

# halves of random signs against a stable reference: at chance within the reference class
rnd = rng.choice([-1., 1.], size=(2, len(frame))) * np.abs(signal)
rpath, rhalf = root / 'r1.tsv', root / 'r1.halves.tsv'
frame.assign(E1=signal + rng.normal(0, 0.1, len(frame))).to_csv(rpath, sep='\t', index=False)
frame.assign(E1_half1=rnd[0], E1_half2=rnd[1]).to_csv(rhalf, sep='\t', index=False)
ctrl = [x for x in tracks if x['group'] == 'ctrl']
rand = job(root / 'rand', 'concordance.py',
           {'tracks': ctrl + [{'label': 'r1', 'path': str(rpath), 'group': 'rand', 'unit': 'r1'}],
            'halves': [h for h in halves if h['label'] in {x['label'] for x in ctrl}] + [{'label': 'r1', 'path': str(rhalf)}]},
           parameters('e1_concordance', reference_condition='ctrl'))
assert result_table(rand, 'split_switching').at_chance.astype(bool).all()

# one chromosome: no interval, no call
one = [h for h in halves if h['label'] in ('c1N', 't1')]
for h in one:
    pd.read_csv(h['path'], sep='\t').query("chrom == 'chr2'").to_csv(root / f"{h['label']}.chr2.tsv", sep='\t', index=False)
alone = job(root / 'alone', 'concordance.py',
            {'tracks': [x for x in tracks if x['label'] in ('c1N', 't1')],
             'halves': [{'label': h['label'], 'path': str(root / f"{h['label']}.chr2.tsv")} for h in one]},
            parameters('e1_concordance', reference_condition='ctrl'))
row = result_table(alone, 'split_switching').iloc[0]
assert pd.isna(row.at_chance) and pd.isna(row.over_chance_low), row
assert result_table(alone, 'by_sample').set_index('sample').loc['t1', 'split_pairs_no_call'] == 1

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
planted = per.loc[[f'planted_{c}' for c in CHROMS]]
assert planted.bins.sum() == interval.sum() and (planted.n_A_to_B + planted.n_B_to_A).sum() == interval.sum()
assert per.loc['quiet', 'n_A_to_B'] + per.loc['quiet', 'n_B_to_A'] == 0 and per.loc['quiet', 'n_toward_A_min_delta'] == 0
assert full['facts']['scope']['regions'] == 4

# the default call: none of the new tables, the same main reading
assert not {'split_switching', 'scoped_switching', 'by_interval'} & set(plain['tables']), plain['tables']
assert result_table(plain, 'by_sample').split_pairs.isna().all()
pd.testing.assert_frame_equal(result_table(plain, 'consensus_switches'), result_table(full, 'consensus_switches'))

# the X part: its own gate and state, never pooled with the autosomes
xframe = pd.concat([frame, frame[frame.chrom == 'chr1'].assign(chrom='chrX')], ignore_index=True)
xsignal = np.concatenate([signal, signal[:N]])
xtracks, xsplit = [], []
for label, cond, e1 in (('c1', 'ctrl', xsignal), ('c2', 'ctrl', xsignal + rng.normal(0, 0.1, len(xframe))),
                        ('x1', 'treat', np.concatenate([signal + rng.normal(0, 0.1, len(frame)), rng.normal(0, 1, N)]))):
    path = root / f'x-{label}.tsv'
    xframe.assign(E1=e1).to_csv(path, sep='\t', index=False)
    xtracks.append({'label': label, 'path': str(path), 'group': cond, 'unit': label})
    spath = root / f'x-{label}.parts.tsv'
    pd.DataFrame([dict(part='autosomes', heldout_strength=2.0, heldout_low=1.6, heldout_high=2.4),
                  dict(part='chrX', heldout_strength=1.5, heldout_low=np.nan, heldout_high=np.nan)]).to_csv(
        spath, sep='\t', index=False)
    xsplit.append({'label': label, 'path': str(spath)})
xr = job(root / 'x', 'concordance.py', {'tracks': xtracks, 'split_summary': xsplit},
         parameters('e1_concordance', reference_condition='ctrl'))
whole = result_table(xr, 'by_sample').set_index('sample')
xparts = result_table(xr, 'by_sample_parts').set_index('sample')
assert whole.loc['x1', 'mean_r_to_reference'] > 0.9 and xparts.loc['x1', 'part'] == 'chrX', xparts
assert bool(xparts.loc['x1', 'shares_little']) and not bool(xparts.loc['c2', 'shares_little']), xparts
assert xparts.own_segregation.str.startswith('cannot be judged').all(), xparts.own_segregation
assert not whole.own_segregation.str.startswith('cannot be judged').any(), whole.own_segregation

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

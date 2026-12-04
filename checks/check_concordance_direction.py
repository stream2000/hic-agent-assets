"""e1_concordance by_sample: direction_to_reference is (A->B - B->A) / bins against each reference sample of another
unit, A and B on that reference sample. Samples whose B regions turned A read negative, the reference samples among
themselves near zero; on_these_data (printed under the main reading) sets the condition beside the reference samples'
own variation, for the share and for the direction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import BIN, job, parameters, result_table

root = Path(sys.argv[1])
rng = np.random.default_rng(1)
n = 600
base = np.sin(np.arange(n) / 11.)
flip = (base < 0) & (np.arange(n) % 5 == 0)          # a fifth of the B bins turn A in the treated samples
tracks = []
for cond in ('ctrl', 'treat'):
    for rep in (1, 2, 3):
        label = f'{cond}{rep}'
        e1 = np.where(flip, -base, base) if cond == 'treat' else base.copy()
        e1 = e1 + rng.normal(0, 0.05, n)
        path = root / f'{label}.tsv'
        pd.DataFrame({'chrom': 'chr1', 'start': np.arange(n) * BIN, 'end': (np.arange(n) + 1) * BIN, 'E1': e1}).to_csv(
            path, sep='\t', index=False)
        tracks.append({'label': label, 'path': str(path), 'group': cond, 'unit': label})
result = job(root / 'job', 'concordance.py', {'tracks': tracks}, parameters('e1_concordance', reference_condition='ctrl'))
by = result_table(result, 'by_sample').set_index('sample')
share = flip.sum() / n
for s in ('treat1', 'treat2', 'treat3'):
    assert abs(by.loc[s, 'direction_to_reference'] + share) < 0.02, by.loc[s]          # B->A: negative
    assert abs(by.loc[s, 'mean_switched_to_reference'] - share) < 0.03, by.loc[s]
for s in ('ctrl1', 'ctrl2', 'ctrl3'):
    assert abs(by.loc[s, 'direction_to_reference']) < 0.02, by.loc[s]
assert 'label_exchange' not in result['tables']
import concordance as conc

# label exchange within registered units: six units with a ctrl and a treat sample each (one unit with two libraries a
# side), a seventh ctrl sample with no treat (kept on its side). Every treat sample turns a fifth of the B bins just past
# 0, so a side's mean turns only when it holds every turned sample and no other: only the labels as given switch them,
# p 1/64 for the share and the direction; with no change, no excess
def write_units(tag, effect):
    items = []
    for u in range(6):
        reps = (1, 2) if u == 0 else (1,)
        for cond in ('ctrl', 'treat'):
            for r in reps:
                label = f'{tag}{cond}_u{u}_{r}'
                e1 = np.where(flip, -0.1 * base, base) if (cond == 'treat' and effect) else base.copy()
                e1 = e1 + rng.normal(0, 0.002, n)
                path = root / f'{label}.tsv'
                pd.DataFrame({'chrom': 'chr1', 'start': np.arange(n) * BIN, 'end': (np.arange(n) + 1) * BIN,
                              'E1': e1}).to_csv(path, sep='\t', index=False)
                items.append({'label': label, 'path': str(path), 'group': cond, 'unit': f'u{u}'})
    path = root / f'{tag}lone.tsv'
    pd.DataFrame({'chrom': 'chr1', 'start': np.arange(n) * BIN, 'end': (np.arange(n) + 1) * BIN,
                  'E1': base + rng.normal(0, 0.002, n)}).to_csv(path, sep='\t', index=False)
    items.append({'label': f'{tag}lone', 'path': str(path), 'group': 'ctrl', 'unit': 'u9'})
    return items
for tag, effect in (('x', True), ('z', False)):
    res = job(root / f'job_{tag}', 'concordance.py', {'tracks': write_units(tag, effect)},
              parameters('e1_concordance', reference_condition='ctrl'))
    ex = result_table(res, 'label_exchange').iloc[0]
    assert ex['units_exchanged'] == 6 and ex['labelings'] == 64 and bool(ex['exact']), ex
    assert ex['labelings_distinct'] == 64, ex                  # the lone ctrl sample stays: no labeling is a swap
    cs = result_table(res, 'consensus_switches').iloc[0]
    assert abs(ex['switched_share'] - cs['switched_mean_sign_all']) < 1e-9, (ex, cs)
    assert pd.isna(cs['mean_direction_low'])
    if effect:
        assert cs['mean_switch_chroms'] == 1
        assert abs(ex['p_share'] - 1 / 64) < 1e-9 and ex['direction'] < 0 and abs(ex['p_direction'] - 1 / 64) < 1e-9, ex
        assert abs(ex['smallest_p_share'] - 1 / 64) < 1e-9, ex
        assert ex['null_median_share'] < ex['switched_share'], ex
    else:
        assert ex['p_share'] > 0.1, ex
# every sample in an exchanged unit: exchanging every unit swaps the sides, so half the labelings differ and the given
# labels (the only switching ones, with their swap) reach p 2 / 2^k, not 1 / 2^k
b = np.r_[np.linspace(0.1, 1, 10), -np.linspace(0.1, 1, 10)]
ex = conc.label_exchange(pd.DataFrame({'c0': b, 'c1': b, 't0': -b, 't1': -b}),
                         {'c0': 'ctrl', 'c1': 'ctrl', 't0': 'treat', 't1': 'treat'},
                         {'c0': 'u0', 't0': 'u0', 'c1': 'u1', 't1': 'u1'}, 'ctrl').iloc[0]
assert ex['labelings'] == 4 and ex['labelings_distinct'] == 2 and ex['smallest_p_share'] == ex['p_share'] == 0.5, ex
for switched_chroms in (0, 2, 3):
    chrom = np.array(['chr1', 'chr2', 'chr3', 'chr4'])
    direction = conc.switch_direction(np.ones(4), np.arange(4) < switched_chroms, np.ones(4, bool), chrom, 'mean')
    assert direction['mean_switch_chroms'] == direction['n_mean_A_to_B'] == switched_chroms
    assert (direction['mean_direction_low'] is not None) == (switched_chroms == 3)

# Twenty equally sized chromosomes, with five A->B switches on only three. The genome interval
# includes zero in both tables. The explicit delta filter retains just the switched bins.
grid = pd.DataFrame([(f'chr{c}', i * BIN, (i + 1) * BIN) for c in range(1, 21) for i in range(100)],
                    columns=['chrom', 'start', 'end'])
reference = np.tile(np.r_[np.ones(50), -np.ones(50)], 20)
changed = (grid.chrom.isin(['chr1', 'chr2', 'chr3']) & (grid.start < 5 * BIN)).to_numpy()
paths = []
for label, values in (('ctrl', reference), ('treat', np.where(changed, -reference, reference))):
    path = root / f'lumpy-{label}.tsv'
    grid.assign(E1=values).to_csv(path, sep='\t', index=False)
    paths.append({'label': label, 'path': str(path), 'group': label})
lumpy = job(root / 'lumpy', 'concordance.py', {'tracks': paths},
            parameters('e1_concordance', reference_condition='ctrl', min_delta=1))
main = result_table(lumpy, 'consensus_switches').iloc[0]
scoped = result_table(lumpy, 'scoped_switching')
full = scoped.loc[scoped.min_delta.isna()].iloc[0]
filtered = scoped.loc[scoped.min_delta.notna()].iloc[0]
assert (main.n_mean_A_to_B, main.n_mean_B_to_A, main.mean_eligible_chroms) == (15, 0, 20)
assert main.mean_direction_low == full.direction_block_low == 0
assert main.mean_direction_high == full.direction_block_high
assert filtered.bins == 15 and filtered.direction_block_low == 1

# Monte Carlo has draws and a sampling resolution, and no exact enumeration floor.
monte = {**ex, 'exact': False}
assert 'Monte Carlo' in conc.exchange_line(monte, 'ctrl')
print('ok')

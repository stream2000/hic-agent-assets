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
said = result['facts']['on_these_data']
assert len(said) == 1 and said[0].startswith('treat vs ctrl: the condition means differ in sign in'), said
assert 'among the ctrl samples (3, their own variation)' in said[0] and 'Which way, (A->B - B->A) / bins: treat -' in said[0], said
# which way on the condition means, said in the same sentence: B->A bins and share, more B->A
assert ' (genome-wide, on the condition means: A->B ' in said[0] and '; B->A 60 of 289 B, 20.8%' in said[0], said
assert (': more B->A on the treat means, by bins and by share of the starting class; a count over chosen regions is another '
        'scope and can go the other way)') in said[0], said
# fewer than five units with samples in both conditions (here none: each sample is its own unit): no label exchange
assert 'label_exchange' not in result['tables'] and not any('exchanging' in x for x in said), said
import importlib.util
spec = importlib.util.spec_from_file_location('conc', Path(__file__).resolve().parent.parent / 'recipes' / 'concordance.py')
conc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conc)
# more A->B bins but a larger share of B turning A (B is the smaller class): both named
mixed = conc.mean_direction({'n_mean_A_to_B': 60, 'n_mean_A': 600, 'n_mean_B_to_A': 40, 'n_mean_B': 200}, 'treat', 'ctrl')
assert 'more A->B by bins, more B->A by share of the starting class' in mixed, mixed
assert conc.mean_direction({}, 'treat', 'ctrl') == ''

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
    assert abs(ex['switched_share'] - cs['switched_mean_sign_all']) < 1e-9, (ex, cs)      # the main reading's share
    if effect:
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
print('ok')

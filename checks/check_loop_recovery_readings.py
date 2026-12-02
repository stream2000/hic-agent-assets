"""loop_recovery reads every strength reading of a per-loop table in one call (by_reading.tsv: the 3 x 3 window, the
single centre pixel, the centre over the donut), each over the loops it can be read at in every sample, with a
chromosome-block interval: its estimate is the fraction of the condition means computed by hand from the summed
observed and expected, the value read (value=) is the range.tsv row, and the interval is the percentile interval of
the same statistic over chromosomes drawn with replacement (_stats.block_weights, seed 0), computed here by hand."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters
from _stats import block_weights

root = Path(sys.argv[1])
rng = np.random.default_rng(3)
samples = {'veh': 'vehicle', 'stim': 'stim', 'kd': 'kd'}
level = {'vehicle': 1.0, 'stim': 2.0, 'kd': 1.3}            # per-loop strength scale by condition
rows = []
for c in range(6):
    for k in range(20):
        fid = f'L{c}_{k}'
        for smp, cond in samples.items():
            e, pe, re, de = (rng.uniform(5, 15) for _ in range(4))
            f = level[cond] * rng.uniform(0.7, 1.3)
            o, po, ro, do = e * f, pe * f * rng.uniform(0.8, 1.4), re * f, de * rng.uniform(0.9, 1.1)
            rows.append(dict(feature_id=fid, chrom1=f'chr{c + 1}', start1=k * 10_000, end1=k * 10_000 + 5_000,
                             chrom2=f'chr{c + 1}', start2=k * 10_000 + 200_000, end2=k * 10_000 + 205_000,
                             sample=smp, condition=cond, center_oe=o / e, center_obs=o, center_exp=e,
                             pixel_obs=po, pixel_exp=pe, ring_obs=ro, ring_exp=re, donut_oe=do / de, donut_obs=do,
                             donut_exp=de))
values = pd.DataFrame(rows)
values.loc[(values.feature_id == 'L0_0') & (values['sample'] == 'kd'), ['center_oe', 'center_obs']] = np.nan  # one loop out
values.to_csv(root / 'values.tsv', sep='\t', index=False)

res = job(root / 'rec', 'loop_recovery.py', {'values': str(root / 'values.tsv')},
          parameters('loop_recovery', reference='stim', treated='vehicle', recovery=['kd'], tail_fraction=None))
by = pd.read_csv(res['tables']['by_reading'], sep='\t').set_index('reading')
rng_tab = pd.read_csv(res['tables']['range'], sep='\t').iloc[0]
assert set(by.index) == {'center_oe', 'center_oe_pixel', 'center_over_donut'}, by


def per_sample(v, reading):
    if reading == 'center_oe_pixel':
        return v.pixel_obs.sum() / v.pixel_exp.sum()
    c = v.center_obs.sum() / v.center_exp.sum()
    return c / (v.donut_obs.sum() / v.donut_exp.sum()) if reading == 'center_over_donut' else c


def fraction(v, reading):
    x = {smp: per_sample(v[v['sample'] == smp], reading) for smp in samples}
    return (x['kd'] - x['veh']) / (x['stim'] - x['veh'])


for reading, row in by.iterrows():
    v = values
    if reading != 'center_oe_pixel':       # the loop missing one centre in one sample leaves every reading using it
        v = values[values.feature_id != 'L0_0']
    want = fraction(v, reading)
    assert np.isclose(row.recovered_fraction_of_means, want, rtol=1e-12), (reading, row, want)
    assert row.n_loops == v.feature_id.nunique() and row.n_blocks == 6, row
    # the interval by hand: the same draws of six chromosomes, each loop entering with its chromosome's multiplicity
    W = block_weights(6)
    chroms = [f'chr{c + 1}' for c in range(6)]
    stats = []
    for w in W:
        mult = dict(zip(chroms, w))
        vv = v.assign(m=v.chrom1.map(mult))
        vv = vv.loc[vv.index.repeat(vv.m)]
        stats.append(fraction(vv, reading) if len(vv) else np.nan)
    stats = np.array(stats)
    lo, hi = np.quantile(stats[np.isfinite(stats)], [0.025, 0.975])
    assert np.isclose(row.recovered_fraction_of_means_block_low, lo, rtol=1e-9) and np.isclose(row.recovered_fraction_of_means_block_high, hi, rtol=1e-9), (reading, row, lo, hi)
    assert row.recovered_fraction_of_means_block_low <= row.recovered_fraction_of_means <= row.recovered_fraction_of_means_block_high, row
# the value read (center_oe) is range.tsv's row, with the same interval
assert np.isclose(rng_tab.recovered_fraction_of_means, by.loc['center_oe', 'recovered_fraction_of_means'], rtol=1e-12)
assert np.isclose(rng_tab.recovered_fraction_of_means_block_low, by.loc['center_oe', 'recovered_fraction_of_means_block_low']) and rng_tab.n_blocks == 6, rng_tab

# value=center_oe_pixel reads the loops' single centre pixel (pixel sums) as the main reading
res2 = job(root / 'rec2', 'loop_recovery.py', {'values': str(root / 'values.tsv')},
           parameters('loop_recovery', reference='stim', treated='vehicle', recovery=['kd'], tail_fraction=None,
                      value='center_oe_pixel'))
r2 = pd.read_csv(res2['tables']['range'], sep='\t').iloc[0]
assert np.isclose(r2.recovered_fraction_of_means, by.loc['center_oe_pixel', 'recovered_fraction_of_means'], rtol=1e-12), r2

# loop_set= reads one class of a classes call: the rows whose classes hold it, as the table cut by hand
values.assign(classes=np.where(values.chrom1.isin(['chr1', 'chr2', 'chr3']), 'left', 'right;wide')).to_csv(
    root / 'classed.tsv', sep='\t', index=False)
values[values.chrom1.isin(['chr4', 'chr5', 'chr6'])].to_csv(root / 'right.tsv', sep='\t', index=False)
kw = dict(reference='stim', treated='vehicle', recovery=['kd'], tail_fraction=None)
r3 = job(root / 'rec3', 'loop_recovery.py', {'values': str(root / 'classed.tsv')}, parameters('loop_recovery', **kw, loop_set='wide'))
r4 = job(root / 'rec4', 'loop_recovery.py', {'values': str(root / 'right.tsv')}, parameters('loop_recovery', **kw))
a, b = (pd.read_csv(r['tables']['by_reading'], sep='\t') for r in (r3, r4))
assert a.equals(b), (a, b)
print('ok')

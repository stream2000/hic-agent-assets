"""virtual_4c_profile: the contacts of one viewpoint bin with every bin of a window, one map (a virtual 4C from Hi-C).

Inputs: map (cooler URI at `resolution`). Params: viewpoint (chrom:position, or chrom:start-end = its midpoint),
region (chrom:start-end, the window), resolution, weight, view (arms | chrom).

Steps (old cooler_region_matrix + viewpoint_profile operators; golden reference ref_v4c.py; CustardPy plot_virtual_4c
reads getmatrix().iloc[anchor // resolution] of the region matrix):
1. cooler Cooler.matrix(balance=weight).fetch(region); the viewpoint row is the bin holding the viewpoint (its row to
   the right and its column to the left of the stored upper triangle). A bin without a stored pixel is 0; a bin the
   balancing masked is NaN;
2. O/E: each bin's balanced contact divided by cooltools expected_cis (balanced.avg, smooth off, ignore_diags of the
   weight) of the view region at the bin's distance from the viewpoint; NaN where the two bins lie in different view
   regions (across a centromere with view arms) or at distances below the weight's ignore_diags (the balancing masked
   them);
3. summary: the mean of the finite O/E over the window's bins with |distance| >= ignore_diags bins.

Outputs: profile.tsv (chrom start end distance_bp balanced oe), summary.tsv (one row)."""
import re

import cooler
import cooltools
import numpy as np
import pandas as pd

from _hic import Timer, arms_view, name_map, read_job, weight_ignore_diags, write_result


def parse(text, what):
    m = re.fullmatch(r'\s*([^:\s]+):([\d,_]+)(?:-([\d,_]+))?\s*', str(text or ''))
    if not m:
        raise ValueError(f'{what} is chrom:position or chrom:start-end, got {text!r}')
    a = int(m.group(2).replace(',', '').replace('_', ''))
    b = int(m.group(3).replace(',', '').replace('_', '')) if m.group(3) else None
    return m.group(1), a, b


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    size = int(clr.binsize)
    if size != int(p['resolution']):
        raise ValueError(f'the map has {size} bp bins, not resolution={p["resolution"]}')
    if not p.get('viewpoint') or not p.get('region'):
        raise ValueError('give viewpoint= (chrom:position) and region= (chrom:start-end, the window to read)')
    vchrom, va, vb = parse(p['viewpoint'], 'viewpoint')
    rchrom, rs, re_ = parse(p['region'], 'region')
    if re_ is None:
        raise ValueError(f'region is chrom:start-end, got {p["region"]!r}')
    names = name_map([vchrom, rchrom], clr.chromnames)
    if vchrom not in names or rchrom not in names:
        raise ValueError(f'chromosome {vchrom if vchrom not in names else rchrom} is not in the map')
    chrom = names[rchrom]
    if names[vchrom] != chrom:
        raise ValueError(f'the viewpoint ({p["viewpoint"]}) is not on the region\'s chromosome ({p["region"]})')
    vpos = va if vb is None else (va + vb) // 2
    length = int(clr.chromsizes[chrom])
    rs, re_ = max(0, rs), min(re_, length)
    if not rs <= vpos < re_:
        raise ValueError(f'the viewpoint {chrom}:{vpos} is outside the region {chrom}:{rs}-{re_}')
    bins = clr.bins().fetch((chrom, rs, re_))
    M = clr.matrix(balance=p['weight']).fetch((chrom, rs, re_))
    first = int(bins.index[0])
    vbin = clr.offset(chrom) + vpos // size
    row = np.asarray(M[vbin - first], dtype=float)
    ig = weight_ignore_diags(clr, p['weight'])
    arms = (job.get('references') or {}).get('arms')
    view = arms_view(clr, arms, [chrom], p['view'])
    exp = cooltools.expected_cis(clr, view_df=view, ignore_diags=ig, smooth=False, aggregate_smoothed=False,
                                 clr_weight_name=p['weight'], nproc=int(job.get('nproc', 1)))
    starts = bins.start.to_numpy()
    vstart = vpos // size * size
    dist = (starts - vstart) // size
    region_of = lambda x: next((r.name for r in view.itertuples() if r.start <= x < r.end), None)
    vreg = region_of(vstart)
    oe = np.full(row.shape, np.nan)
    for name in view.name:
        curve = exp.loc[exp.region1 == name].set_index('dist')['balanced.avg']
        same = np.array([region_of(s) == name for s in starts]) if name == vreg else np.zeros(len(starts), bool)
        if not same.any():
            continue
        e = curve.reindex(np.abs(dist[same])).to_numpy(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            oe[same] = np.where(np.abs(dist[same]) >= ig, row[same] / e, np.nan)
    prof = pd.DataFrame({'chrom': chrom, 'start': starts, 'end': bins.end.to_numpy(), 'distance_bp': dist * size,
                         'balanced': row, 'oe': oe})
    prof.to_csv(out / 'profile.tsv', sep='\t', index=False, float_format='%.17g')
    outside = np.abs(dist) >= ig
    finite = outside & np.isfinite(oe)
    summary = {'mean_oe': float(oe[finite].mean()) if finite.any() else np.nan,
               'n_bins': int(len(prof)), 'n_bins_outside_mask': int(outside.sum()), 'n_finite': int(finite.sum()),
               'n_masked': int(np.isnan(row).sum()), 'viewpoint_bin_start': int(vstart)}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    notes = []
    if not finite.any():
        raise ValueError(f'no bin of {chrom}:{rs}-{re_} has a finite O/E with the viewpoint {chrom}:{vpos}; the '
                         'viewpoint bin may be masked by the balancing')
    if np.isnan(row).all():
        raise ValueError(f'the viewpoint bin {chrom}:{vstart} is masked by the balancing (weight NaN)')
    if summary['n_masked']:
        notes.append(f'{summary["n_masked"]} of {len(prof)} bins are masked by the balancing (NaN)')
    cross = int((np.isfinite(row) & np.isnan(oe) & outside).sum())
    if cross:
        notes.append(f'{cross} bins lie in another view region than the viewpoint (across the centromere) and have no O/E')
    facts = {'chrom': chrom, 'viewpoint': f'{chrom}:{vpos}', 'viewpoint_bin': f'{chrom}:{vstart}-{vstart + size}',
             'region': f'{chrom}:{rs}-{re_}', 'bin_size': size, 'weight': p['weight'], 'ignore_diags': ig,
             'ignore_diags_source': f'bins/{p["weight"]} attribute (2 when not recorded)',
             'view': 'chrom' if (p['view'] == 'chrom' or arms is None) else 'arms', 'seconds': timer.seconds(),
             'tool': f'cooler {cooler.__version__} Cooler.matrix(balance).fetch; cooltools {cooltools.__version__} '
                     'expected_cis (balanced.avg, smooth off)'}
    write_result(job, tables={'summary': out / 'summary.tsv', 'profile': out / 'profile.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

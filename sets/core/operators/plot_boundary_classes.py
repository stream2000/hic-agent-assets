"""Plotting verb: per-boundary change (boundary_classes), after CustardPy custardpy_clustering_boundary.

The lab script draws each boundary's insulation difference to the first sample as a heatmap, one row per boundary
and one column per sample, Ward-clustered, blue-white-red (heatmap.diff.clustered.pdf, :161-194). Here, per
analysis (full depth / each same-depth seed, each window), the left panel is the same picture: one row per boundary,
one column per cross-condition pair, the change in insulation depth b - a (negative = the boundary weakened, blue),
rows ordered by their mean change instead of clustered (the measure classifies each boundary against the replicate
bound; no cluster count to choose). The right panel gives each pair's share of weakened / within-noise /
strengthened boundaries (the measure's numbers), with the within-condition pair's share beyond the bound marked:
that is how often two samples of one condition differ by as much."""
import numpy as np
import pandas as pd

from ._common import read_table
from ._limits import nothing_to_draw
from ._plotting import SIGNED, caption, figure, plt, show

KEYS = ('branch', 'depth_seed', 'window_bp')
CLASS_COLOURS = {'weakened': '#1310cc', 'within_noise': '#dddddd', 'strengthened': '#d10a3f'}
CLASS_WORDS = {'weakened': 'weakened', 'within_noise': 'within noise', 'strengthened': 'strengthened'}


def run(ctx, inputs, params):
    pairs = pd.concat([read_table(o.path)[0] for o in inputs['pairs']], ignore_index=True)
    positions = pd.concat([read_table(o.path)[0] for o in inputs['positions']], ignore_index=True)
    if positions.empty:
        raise nothing_to_draw(params['name'], '0 boundaries')
    keys = [k for k in KEYS if k in positions]
    groups = list(positions.groupby(keys, sort=False, dropna=False))
    fig, axes = plt.subplots(len(groups), 2, figsize=(13, 4.2 * len(groups)), squeeze=False,
                             gridspec_kw={'width_ratios': [1.1, 1]})
    rows = []
    for (heat, bars), (key, part) in zip(axes, groups):
        key = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        label = 'full depth' if key.get('branch') == 'main' else f"same depth, seed {show(key.get('depth_seed'))}"
        label += f" · window {float(key['window_bp']) / 1000:g} kb" if 'window_bp' in key else ''
        part = part.assign(pair=part.sample_a + ' → ' + part.sample_b)
        grid = part.pivot_table(index='feature_id', columns='pair', values='delta')
        grid = grid.loc[grid.mean(axis=1).sort_values().index]
        limit = float(np.nanquantile(np.abs(grid.to_numpy()), 0.98)) or 1.0
        im = heat.imshow(grid.to_numpy(), aspect='auto', cmap=SIGNED, vmin=-limit, vmax=limit, interpolation='nearest')
        heat.set_xticks(range(grid.shape[1]), grid.columns, rotation=30, ha='right', fontsize=7)
        heat.set_yticks([])
        heat.set_ylabel(f'control boundaries ({grid.shape[0]}, sorted by mean change)')
        heat.set_title(f'{label}: insulation depth change of each boundary (b − a)', fontsize=9)
        fig.colorbar(im, ax=heat, pad=0.01, label='insulation depth change')
        p = pairs.loc[np.logical_and.reduce([pairs[k].astype(str) == str(v) for k, v in key.items() if k in pairs])] \
            if key else pairs
        across = p.loc[p.pair == 'across']
        names = list(across.sample_a + ' → ' + across.sample_b)
        left = np.zeros(len(across))
        for cls, column in (('weakened', 'frac_weakened'), ('within_noise', 'frac_within_noise'),
                            ('strengthened', 'frac_strengthened')):
            values = across[column].to_numpy(dtype=float)
            bars.barh(range(len(across)), values, left=left, color=CLASS_COLOURS[cls], label=CLASS_WORDS[cls])
            left += values
        same = p.loc[p.pair == 'within_condition']
        for _, r in same.iterrows():
            bars.axvline(float(r.frac_beyond), color='black', linestyle='--', linewidth=0.8)
        bars.set_yticks(range(len(across)), names, fontsize=7)
        bars.invert_yaxis()
        bars.set_xlim(0, 1)
        bars.set_xlabel('fraction of boundaries')
        bars.set_title(f'{label}: the three classes in each cross-condition pair', fontsize=9)
        bars.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
        rows.append(part.assign(**{k: v for k, v in key.items()})[[*keys, 'feature_id', 'sample_a', 'sample_b',
                                                                     'delta', 'class']])
    fig.suptitle('Per-boundary change: each control boundary weakened, within noise or strengthened in each cross-condition pair', fontsize=11)
    caption(fig, 'Left: one boundary per row, one sample pair per column (control replicate a → sample b of another condition); blue = boundary weakened, red = strengthened. '
                 'Right: the share of the three classes in each pair; the dashed line is the share that crosses the bound between two samples of the same condition anyway. Only a weakened share well above the dashed line '
                 'means more weakened boundaries than the difference between replicates.')
    data = pd.concat(rows, ignore_index=True)
    return figure(ctx, params['name'], fig, data, params['formats'],
                  facts={'plot': 'boundary_classes'}, stats={'n_panels': len(groups)})

"""Plotting verb: APA (aggregate peak analysis) heatmaps from the pileup cells measure_loops writes.

One heatmap per sample and branch (and depth seed): the mean O/E of every offset (offset_x, offset_y in bins
around the loop centre, ±flank), the value measure_loops' summary averages over the centre square. Colour
scale: one shared range for all panels, from 1 (= the distance average) up to the largest cell mean, so panels
compare. The panel title gives the sample's APA (the centre cells' mean, center_window² cells) as in the summary."""
import numpy as np
import pandas as pd

from ._common import read_table
from ._limits import DataUnavailable
from ._plotting import CONTACTS, figure, plt, show

NO_LOOPS = ('no loop was measured (0 valid pileup cells: the reference loop set is empty, or none of its loops lies '
            'within min_distance-max_distance on the analysed chromosomes)')


def run(ctx, inputs, params):
    cells = pd.concat([read_table(obj.path)[0] for obj in inputs['cells']], ignore_index=True)
    # 0 loops measured is a limit of the data, not a fault: the plot is unavailable with the reason, the rest of the
    # run is delivered (MAINLINE-BUGS 11-15: an empty reference loop set failed the whole compose)
    if not len(cells) or not cells.n_valid.fillna(0).gt(0).any():
        raise DataUnavailable('APA plot: ' + NO_LOOPS)
    keys = [c for c in ('branch', 'depth_seed', 'analysis', 'sample') if c in cells]
    parts = list(cells.groupby(keys, sort=False, dropna=False))
    vmax = float(np.nanmax(cells.value_mean)) if len(cells) else 1.0
    cols = min(len(parts), 4)
    rows = -(-len(parts) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    half = params['center_window'] // 2
    empty = []
    for ax, (key, part) in zip(axes.ravel(), parts):
        label = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        if not part.n_valid.fillna(0).gt(0).any():
            # this sample measured no loop: a labelled empty panel, not a NaN axis
            empty.append(' '.join(show(v) for v in label.values() if show(v)))
            ax.text(0.5, 0.5, '0 loops measured', ha='center', va='center', fontsize=8, transform=ax.transAxes)
            ax.set_title(' '.join(show(v) for k, v in label.items() if k != 'branch' and show(v)), fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        grid = part.pivot_table(index='offset_y', columns='offset_x', values='value_mean')
        centre = part.loc[part.offset_x.abs().le(half) & part.offset_y.abs().le(half)]
        apa = centre.value_sum.sum() / centre.n_valid.sum() if centre.n_valid.sum() else np.nan
        extent = [grid.columns.min() - 0.5, grid.columns.max() + 0.5, grid.index.max() + 0.5, grid.index.min() - 0.5]
        im = ax.imshow(grid.to_numpy(), cmap=CONTACTS, vmin=1, vmax=max(vmax, 1.0), extent=extent, interpolation='nearest')
        ax.set_title(' '.join(filter(None, [f"seed {show(label['depth_seed'])}" if show(label.get('depth_seed')) else '']
                                       + [show(v) for k, v in label.items() if k not in ('branch', 'depth_seed')]))
                     + f"\n{label.get('branch', 'main')} APA {apa:.3g}", fontsize=8)
        ax.set_xlabel('offset (bins)')
        ax.set_ylabel('offset (bins)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='O/E')
    for ax in axes.ravel()[len(parts):]:
        ax.axis('off')
    fig.tight_layout()
    data = cells[keys + ['offset_x', 'offset_y', 'value_mean', 'n_valid']]
    return figure(ctx, params['name'], fig, data, params['formats'], facts={'plot': 'apa'},
                  stats={'n_panels': len(parts), **({'panels_without_loops': empty} if empty else {})})

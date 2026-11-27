"""Plotting verb: on-diagonal pileups at 1D sites from the pileup cells measure_loops writes with sites.

One heatmap per sample and branch (and depth seed): log2 of the mean O/E of every offset (offset_x, offset_y in bins
around the site, +-flank). Colour: blue-white-red on one symmetric range shared by all panels, +-the largest |log2|
cell (0 = the distance average), so panels compare. The title gives the insulation strength of the sample's mean
pileup (coolpup.py 1.1.0 get_insulation_strength), the number measure_loops' summary gives as site_insulation."""
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from ._common import read_table
from ._insulation_strength import insulation_strength
from ._limits import DataUnavailable
from ._plotting import SIGNED, caption, figure, plt, show


def run(ctx, inputs, params):
    cells = pd.concat([read_table(obj.path)[0] for obj in inputs['cells']], ignore_index=True)
    if not len(cells) or not cells.n_valid.fillna(0).gt(0).any():
        raise DataUnavailable('site pileup plot: no site was measured (0 valid pileup cells: the site set is empty or '
                              'none of its sites lies on the analysed chromosomes)')
    keys = [c for c in ('branch', 'depth_seed', 'analysis', 'sample') if c in cells]
    parts = list(cells.groupby(keys, sort=False, dropna=False))
    with np.errstate(divide='ignore', invalid='ignore'):
        logs = np.log2(cells.value_mean.to_numpy(dtype=float))
    finite = logs[np.isfinite(logs)]
    limit = float(np.abs(finite).max()) if len(finite) and np.abs(finite).max() > 0 else 1.0
    norm = Normalize(-limit, limit)
    cols = min(len(parts), 4)
    rows = -(-len(parts) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.1 * rows), squeeze=False)
    cmap = SIGNED.copy()
    cmap.set_bad('#cccccc')
    for ax, (key, part) in zip(axes.ravel(), parts):
        label = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        grid = part.pivot_table(index='offset_y', columns='offset_x', values='value_mean', dropna=False)
        strength = insulation_strength(grid.to_numpy())
        extent = [grid.columns.min() - 0.5, grid.columns.max() + 0.5, grid.index.max() + 0.5, grid.index.min() - 0.5]
        with np.errstate(divide='ignore', invalid='ignore'):
            im = ax.imshow(np.log2(grid.to_numpy()), cmap=cmap, norm=norm, extent=extent, interpolation='nearest')
        ax.set_title(' '.join(filter(None, [f"seed {show(label['depth_seed'])}" if show(label.get('depth_seed')) else '']
                                       + [show(v) for k, v in label.items() if k not in ('branch', 'depth_seed')]))
                     + f"\n{label.get('branch', 'main')} insulation {strength:.3g}", fontsize=8)
        ax.set_xlabel('offset (bins)')
        ax.set_ylabel('offset (bins)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='log2 O/E')
    for ax in axes.ravel()[len(parts):]:
        ax.axis('off')
    fig.tight_layout()
    caption(fig, 'Mean O/E around the sites (0 = the distance average); grey = no valid pixel (masked diagonals). '
                 'Insulation = within-side over cross quadrants (coolpup.py), > 1 insulating.')
    data = cells[keys + ['offset_x', 'offset_y', 'value_mean', 'n_valid']]
    return figure(ctx, params['name'], fig, data, params['formats'], facts={'plot': 'site_pileup'},
                  stats={'n_panels': len(parts)})

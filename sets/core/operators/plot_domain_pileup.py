"""Plot the delivered rescaled domain pileup matrices without recomputing them."""
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from ._common import read_table
from ._limits import DataUnavailable
from ._plotting import SIGNED, caption, figure, plt, show


def run(ctx, inputs, params):
    cells = pd.concat([read_table(obj.path)[0] for obj in inputs['cells']], ignore_index=True)
    values = cells['value'].to_numpy(dtype=float)
    positive = np.isfinite(values) & (values > 0)
    if not positive.any():
        raise DataUnavailable('domain pileup plot: no finite positive O/E cells')
    logs = np.full(len(cells), np.nan)
    logs[positive] = np.log2(values[positive])
    limit = np.abs(logs[positive]).max() or 1.0
    norm = Normalize(-limit, limit)
    cmap = SIGNED.copy()
    cmap.set_bad('#cccccc')
    keys = [k for k in ('window_bp', 'sample', 'condition', 'annotation') if k in cells]
    panels = list(cells.assign(log2_oe=logs).groupby(keys, sort=False, dropna=False))
    columns = min(len(panels), 4)
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.1 * rows), squeeze=False)
    for ax, (key, panel) in zip(axes.flat, panels):
        grid = panel.pivot(index='row', columns='col', values='log2_oe')
        im = ax.imshow(grid.to_numpy(), cmap=cmap, norm=norm, interpolation='nearest')
        labels = dict(zip(keys, key))
        details = [labels['condition']]
        if (annotation := show(labels.get('annotation'))) and annotation != 'all':
            details.append(annotation)
        if window := show(labels.get('window_bp')):
            details.append(f'{window} bp insulation window')
        ax.set_title(f"{labels['sample']}\n" + ' · '.join(details), fontsize=8, wrap=True)
        ax.set_xlabel('Rescaled column')
        ax.set_ylabel('Rescaled row')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='log₂ O/E')
    for ax in axes.ravel()[len(panels):]:
        ax.axis('off')
    caption(fig, 'Log₂ of the mean O/E in each rescaled cell. Grey cells have no positive finite O/E.')
    return figure(ctx, params['name'], fig, cells, params['formats'],
                  facts={'plot': 'domain_rescaled_pileup'}, stats={'n_panels': len(panels)})

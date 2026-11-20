"""Plotting verb: saddle plots from the saddle cells (sums and counts per pair of E1 groups).

One panel per sample and branch (and depth seed): mean O/E per pair of groups, groups ordered from the lowest
reference E1 (B) to the highest (A), log2 colour scale centred on 0 (= expected), blue->white->red as the lab
scripts colour signed values; the outer groups that hold the bins outside the quantile range (cooltools' first
and last group) are left out, as cooltools' saddleplot does. Title: the sample and its compartment strength
(AA+BB)/(AB+BA) from the same cells (cooltools saddle_strength at `corner_bins`), the number
compartment_strength reports."""
import numpy as np
from cooltools.api.saddle import saddle_strength
import pandas as pd

from ._common import read_table
from ._plotting import SIGNED, figure, plt


def strength(sums, counts, corner):
    """cooltools saddle_strength at corner_bins, on the inner groups, as compartment_strength computes it."""
    return float(saddle_strength(sums, counts)[corner])


def run(ctx, inputs, params):
    cells = pd.concat([read_table(obj.path)[0] for obj in inputs['cells']], ignore_index=True)
    keys = [c for c in ('branch', 'depth_seed', 'sample') if c in cells]
    parts = list(cells.groupby(keys, sort=False, dropna=False))
    cols = min(len(parts), 4)
    rows = -(-len(parts) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.1 * rows), squeeze=False)
    out = []
    for ax, (key, part) in zip(axes.ravel(), parts):
        n = int(part.group_i.max()) + 1
        sums = np.full((n, n), np.nan)
        counts = np.full((n, n), np.nan)
        sums[part.group_i, part.group_j] = part['sum']
        counts[part.group_i, part.group_j] = part['count']
        inner_s, inner_c = sums[1:-1, 1:-1], counts[1:-1, 1:-1]
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.log2(inner_s / inner_c)
        limit = params['log2_limit']
        im = ax.imshow(ratio, cmap=SIGNED, vmin=-limit, vmax=limit, interpolation='nearest')
        label = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        ax.set_title(f"{label.get('sample')} {label.get('branch', 'main')}"
                     + (f" seed {int(label['depth_seed'])}" if not pd.isna(label.get('depth_seed', np.nan)) else '')
                     + f"\nstrength {strength(inner_s, inner_c, params['corner_bins']):.3g}", fontsize=8)
        ax.set_xlabel(f"{params['track_label']} group (B -> A)", fontsize=7)
        ax.set_ylabel(f"{params['track_label']} group (B -> A)", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='log2 O/E')
        i, j = np.indices(ratio.shape)
        out.append(pd.DataFrame({**{k: v for k, v in label.items()}, 'group_i': i.ravel() + 1, 'group_j': j.ravel() + 1,
                                 'log2_obs_over_exp': ratio.ravel()}))
    for ax in axes.ravel()[len(parts):]:
        ax.axis('off')
    fig.tight_layout()
    return figure(ctx, params['name'], fig, pd.concat(out, ignore_index=True), params['formats'],
                  facts={'plot': 'saddle'}, stats={'n_panels': len(parts)})

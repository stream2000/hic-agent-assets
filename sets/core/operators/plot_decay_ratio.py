"""Plotting verb: P(s) against the control by distance, log2 ratio on a logarithmic distance axis.

Reads decay_ratio's table (log2 ratio of each sample and condition to the control, per log bin) and draws, for each
compared condition, its samples against the control mean as thin lines and the condition mean as a thick line, at
the bin's geometric mid-distance, full depth (branch main) only; a zero line marks the control level. Positive = more
contacts at that distance than the control."""
import numpy as np
import pandas as pd

from ._common import read_table
from ._plotting import COLOURS, STYLES, figure, plt


def run(ctx, inputs, params):
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['ratios']], ignore_index=True)
    if 'branch' in table:
        table = table.loc[table.branch.eq('main')]
    table = table.loc[table.against.eq('control_mean')].assign(distance_bp=lambda t: np.sqrt(t.low_bp * t.high_bp))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    conditions = list(dict.fromkeys(table.condition))
    for i, condition in enumerate(conditions):
        colour = COLOURS[i % len(COLOURS)]
        part = table.loc[table.condition.eq(condition)]
        for k, (sample, rows) in enumerate(part.loc[part['sample'].fillna('').astype(str).ne('')].groupby('sample', sort=False)):
            ax.plot(rows.distance_bp, rows.log2_ratio, color=colour, linestyle=STYLES[k % len(STYLES)], linewidth=0.8,
                    alpha=0.6, label=str(sample))
        mean = part.loc[part['sample'].fillna('').astype(str).eq('')]
        ax.plot(mean.distance_bp, mean.log2_ratio, color=colour, linewidth=2.2, label=f'{condition} (mean)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('genomic distance (bp)')
    ax.set_ylabel('log2 P(s) / control mean')
    ax.legend(fontsize=7)
    ax.set_title('P(s) against the control by distance (positive = more contacts)', fontsize=9)
    fig.tight_layout()
    data = table[['condition', 'sample', 'low_bp', 'high_bp', 'distance_bp', 'log2_ratio']]
    return figure(ctx, params['name'], fig, data, params['formats'], facts={'plot': 'decay_ratio'},
                  stats={'n_conditions': len(conditions)})

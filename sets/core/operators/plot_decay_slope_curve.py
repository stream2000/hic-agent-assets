"""Plotting verb: the local slope of P(s) against distance, one line per sample.

Reads contact_decay's slope tables and draws the rows kind=local, region=combined (the derivative of log P(s)
against log s between adjacent log bins of the combined balanced curve, cooltools combine_binned_expected) at the
geometric mid-distance of the two bins, coloured by condition, line style by replicate order. A description: the
maximum (the shallowest slope) sits near the average extruded loop size (Gassler et al. 2017)."""
import numpy as np
import pandas as pd

from ._common import read_table
from ._plotting import COLOURS, STYLES, figure, plt


def run(ctx, inputs, params):
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['slopes']], ignore_index=True)
    table = table.loc[table.kind.eq('local') & table.region.eq('combined')]
    table = table.assign(distance_bp=np.sqrt(table.low_bp.clip(lower=1) * table.high_bp))
    table = table.loc[table.distance_bp.ge(params['min_distance'])]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    conditions = list(dict.fromkeys(table.condition))
    seen = {}
    for sample, part in table.groupby('sample', sort=False):
        condition = part.condition.iloc[0]
        k = seen.setdefault(condition, [])
        k.append(sample)
        ax.plot(part.distance_bp, part.slope, color=COLOURS[conditions.index(condition) % len(COLOURS)],
                linestyle=STYLES[(len(k) - 1) % len(STYLES)], linewidth=1.2, label=str(sample))
    ax.set_xscale('log')
    ax.set_xlabel('genomic distance (bp)')
    ax.set_ylabel('local slope d log P / d log s')
    ax.legend(fontsize=7)
    ax.set_title('Local slope of P(s) (balanced, chromosomes combined)', fontsize=9)
    fig.tight_layout()
    data = table[['sample', 'condition', 'low_bp', 'high_bp', 'distance_bp', 'slope']]
    return figure(ctx, params['name'], fig, data, params['formats'], facts={'plot': 'decay_slope_curve'},
                  stats={'n_samples': int(table['sample'].nunique())})

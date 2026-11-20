"""Plotting verb: the genome-wide compartment picture, one panel per chromosome with every sample's E1.

Reads PC1 tracks (chrom, start, end, E1, signed so A is positive) and draws per chromosome either lines (one per
sample, plotCompartmentGenome's default) or a heatmap (one row per sample, its --heatmap mode). The lab script
fixes the scale at ±0.05 for Juicer's eigenvector; cooltools' E1 is on another scale, so the default here is
symmetric around 0 at the largest |E1| drawn (`limit` gives a fixed one)."""
import numpy as np
import pandas as pd

from ._common import read_table
from ._plotting import SIGNED, figure, line_styles, mb_ticks, plt


def run(ctx, inputs, params):
    frames = []
    for obj in inputs['tracks']:
        frame = read_table(obj.path)[0]
        frames.append(frame.assign(sample=obj.facts.get('sample'), condition=obj.facts.get('condition'))
                      [['sample', 'condition', 'chrom', 'start', 'end', 'E1']])
    table = pd.concat(frames, ignore_index=True)
    chroms = list(dict.fromkeys(table.chrom))
    if params['chroms']:
        chroms = [c for c in chroms if c in params['chroms']]
    table = table.loc[table.chrom.isin(chroms)]
    limit = params['limit'] or float(np.nanmax(np.abs(table.E1))) or 1.0
    samples = list(dict.fromkeys(table['sample']))
    styles = line_styles(zip(table['sample'], table.condition))
    fig, axes = plt.subplots(len(chroms), 1, figsize=(18, 1.6 * len(chroms) + 0.6), squeeze=False)
    for ax, chrom in zip(axes[:, 0], chroms):
        part = table.loc[table.chrom == chrom]
        end = int(part.end.max())
        if params['style'] == 'heatmap':
            grid = part.pivot_table(index='sample', columns='start', values='E1').reindex(samples)
            im = ax.imshow(grid.to_numpy(), cmap=SIGNED, vmin=-limit, vmax=limit, aspect='auto',
                           extent=[0, end, len(samples) - 0.5, -0.5], interpolation='nearest')
            ax.set_yticks(range(len(samples)), samples, fontsize=7)
            fig.colorbar(im, ax=ax, pad=0.01, label='E1')
        else:
            for sample, s in part.groupby('sample', sort=False):
                ax.plot((s.start + s.end) / 2, s.E1, linewidth=0.8, label=sample, **styles[sample])
            ax.axhline(0, color='grey', linewidth=0.5)
            ax.set_ylim(-limit, limit)
            ax.set_ylabel('E1')
        ax.set_xlim(0, end)
        mb_ticks(ax, 0, end, n=10)
        ax.set_title(chrom, fontsize=9, loc='left')
    if params['style'] != 'heatmap':
        axes[0, 0].legend(fontsize=7, ncol=min(len(samples), 6), loc='upper right')
    axes[-1, 0].set_xlabel('position (Mb)')
    fig.tight_layout()
    return figure(ctx, params['name'], fig, table, params['formats'], facts={'plot': 'compartment_genome'},
                  stats={'n_chroms': len(chroms), 'n_samples': len(samples)})

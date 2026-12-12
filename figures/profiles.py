"""The E1 columns of profiles.tsv, in chromosome order, with the baseline first and samples grouped by condition."""
from itertools import groupby

from _figure import condition_colours, number


def draw(jobs, params, plt, read):
    import numpy as np
    job, = jobs
    rows = read(job, 'profiles.tsv')
    if not rows:
        raise ValueError('profiles.tsv has no bins in the selected region')
    genome = str(job.params.get('chrom')).lower() == 'genome'
    labels = list(rows[0])[2:]
    groups = {item['label']: item.get('group', '') for item in job.inputs.get('tracks', [])}
    if job.inputs.get('reference'):
        groups['baseline'] = 'baseline'
    conditions = list(dict.fromkeys(groups.get(label, '') for label in labels))
    order = sorted(labels, key=lambda label: (conditions.index(groups.get(label, '')), label))
    colours = condition_colours(plt, [g for g in conditions if g not in ('', 'baseline')])
    fig, axes = plt.subplots(len(order), 1, figsize=(14 if genome else 10, 0.42 * len(order) + 0.8), sharex=True,
                             squeeze=False)
    axes = axes[:, 0]
    # Draw chromosome runs separately, retaining each first bin without joining the end of the previous chromosome.
    offset, ticks, chroms = 0.0, [], []
    for chrom, bins in groupby(rows, key=lambda row: row['chrom']):
        bins = list(bins)
        x = offset + np.array([int(row['start']) for row in bins]) / 1e6
        if chroms:
            for ax in axes:
                ax.axvline(offset - 0.5, color='0.75', lw=0.4)
        for ax, label in zip(axes, order):
            y = np.array([number(row[label]) for row in bins], dtype=float)
            ax.fill_between(x, 0, np.maximum(y, 0), color='#c0392b', linewidth=0, step='mid')
            ax.fill_between(x, 0, np.minimum(y, 0), color='#2e6fb7', linewidth=0, step='mid')
        chroms.append(chrom)
        ticks.append((offset + x[-1]) / 2)
        offset = x[-1] + 1
    for ax, label in zip(axes, order):
        limit = max(abs(v) for v in ax.dataLim.intervaly)
        if np.isfinite(limit) and limit:
            ax.set_ylim(-limit, limit)
        ax.set_yticks([])
        group = groups.get(label, '')
        ylabel = f'{label}\n{group}' if group and group != label else label
        ax.set_ylabel(ylabel, rotation=0, ha='right', va='center', fontsize=6, color=colours.get(group, 'black'))
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
    if genome:
        axes[-1].set_xticks(ticks)
        axes[-1].set_xticklabels(chroms, fontsize=6, rotation=90)
        axes[-1].set_xlabel('chromosome')
    else:
        axes[-1].set_xlabel(f'{chroms[0]} (Mb)')
    return fig, 0

"""One row per contrast and feature, with the changes from the same tracks side by side."""
from collections import defaultdict

from _figure import number


def draw(jobs, params, plt, read):
    panels = {}
    changes = {}
    points = defaultdict(list)
    for i, job in enumerate(jobs):
        for r in read(job, 'associations.tsv'):
            key = (i, r['condition'], r['reference_condition'], r['y'])
            panels.setdefault(key, {})[r['x']] = number(r['spearman'])
            changes.setdefault(r['x'], None)
        for r in read(job, 'paired.tsv'):
            key = (i, r['condition'], r['reference_condition'], r['feature'])
            points[key, r['x']].append((float(r['feature_value']), float(r['delta'])))

    fig, axes = plt.subplots(len(panels), len(changes), squeeze=False, layout='constrained',
                             figsize=(4.6 * len(changes), 3.4 * len(panels)), sharex='row')
    for row, (key, correlations) in zip(axes, panels.items()):
        i, condition, reference, feature = key
        for ax, change in zip(row, changes):
            if change not in correlations:
                ax.set_visible(False)
                continue
            pairs = points[key, change]
            ax.axhline(0, color='#7b828b', linestyle='--', linewidth=0.8)
            if pairs:
                ax.scatter(*zip(*pairs), s=7, alpha=0.35, linewidths=0, color='#146487')
            else:
                ax.text(0.5, 0.6, 'No paired windows', transform=ax.transAxes, ha='center')
            rho = correlations[change]
            stat = f'ρ = {rho:.3f}' if rho is not None else 'ρ unavailable'
            prefix = f'{jobs[i].label} · ' if len(jobs) > 1 else ''
            ax.set_title(f'{prefix}{condition} − {reference}   ·   {stat}   ·   n = {len(pairs):,}', fontsize=9)
            ax.set_xlabel(feature)
            ax.set_ylabel(change.replace('_', ' ').replace('oci', 'OCI'))
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
    return fig, 0

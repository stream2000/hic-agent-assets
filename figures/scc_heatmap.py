"""Figure scc_heatmap: the genome-wide similarity of every pair of maps as a sample-by-sample heatmap, rows and columns
in the order of a hierarchical clustering (dendrogram above), each cell with its value and each label in its
condition's colour: HiCRep SCC from replicate_scc, or GenomeDISCO, HiC-Spector and QuASAR-Rep from
replicate_reproducibility (one panel each, in the order the first score clusters)."""

from _figure import condition_colours, number
from pair_matrix import clustering

SCORES = {'genomedisco': 'GenomeDISCO', 'hic_spector': 'HiC-Spector', 'quasar_rep': 'QuASAR-Rep'}


def scores_of(job, read, branch):
    """({score title: {(a, b): value}}, what was read)."""
    if (job.out / 'scc.tsv').is_file():
        rows = [r for r in read(job, 'scc.tsv') if r.get('chrom') == 'ALL']
        branches = {r.get('branch') for r in rows}
        chosen = branch if branch in branches else 'main'
        pairs = {(r['sample_a'], r['sample_b']): number(r.get('scc')) for r in rows if r.get('branch') == chosen}
        what = 'equal depth' if chosen == 'depth' else "each map's own depth"
        return {'SCC': pairs}, f'HiCRep SCC, genome, {what}'
    rows = read(job, 'summary.tsv')
    return {title: {(r['sample_a'], r['sample_b']): number(r.get(column)) for r in rows}
            for column, title in SCORES.items() if any(number(r.get(column)) is not None for r in rows)}, 'genome-wide'


def draw(jobs, params, plt, read):
    import numpy as np
    from scipy.cluster import hierarchy
    job = jobs[0]                 # one group job: every pair of the call in one table
    scores, what = scores_of(job, read, params['branch'])
    samples = list(dict.fromkeys(s for pairs in scores.values() for pair in pairs for s in pair))
    shown = samples[:params['max_samples']]
    if len(shown) < 2:
        raise ValueError('fewer than two maps to display')
    if len(shown) < len(samples):
        what += f', clustering the first {len(shown)} of {len(samples)} maps'
    matrices = {}
    for title, pairs in scores.items():
        m = np.full((len(shown), len(shown)), np.nan)
        np.fill_diagonal(m, 1.0)
        for (a, b), v in pairs.items():
            if a in shown and b in shown and v is not None:
                m[shown.index(a), shown.index(b)] = m[shown.index(b), shown.index(a)] = v
        matrices[title] = m
    first = next(iter(matrices.values()))
    order, joins = clustering(range(len(shown)), lambda i, j: number(first[i, j]), params['linkage'])
    tree = np.asarray(joins, dtype=float)
    labels = [shown[i] for i in order]
    if not np.isfinite(first[np.triu_indices(len(shown), 1)]).any():
        raise ValueError(f'no valid {next(iter(matrices))} pairs to cluster in the selected maps')
    if np.isnan(first).any():
        what += ', blank pairs use the largest distance for clustering'
    condition = {s: job.conditions.get(s, s) for s in shown}
    names = list(dict.fromkeys(condition[s] for s in shown))
    colours = condition_colours(plt, names)
    size = 0.42 * len(shown) + 1.4
    fig = plt.figure(figsize=((size + 0.5) * len(matrices) + 1.2, size + 1.6), layout='constrained')
    grid = fig.add_gridspec(2, 2 * len(matrices), height_ratios=[1, 4], width_ratios=[size, 0.25] * len(matrices))
    for k, (title, m) in enumerate(matrices.items()):
        top = fig.add_subplot(grid[0, 2 * k])
        hierarchy.dendrogram(tree, ax=top, color_threshold=0, above_threshold_color='0.4', no_labels=True)
        top.set_xlim(0, 10 * len(shown))          # dendrogram leaves sit at 5, 15, ...: one column each
        top.axis('off')
        axis = fig.add_subplot(grid[1, 2 * k])
        ordered = m[np.ix_(order, order)]
        off = ordered[~np.eye(len(shown), dtype=bool)]
        low = float(np.nanmin(off)) if np.isfinite(off).any() else 0.0
        high = 1.0 if title == 'SCC' or not np.isfinite(off).any() else float(np.nanmax(off))
        image = axis.imshow(ordered, cmap='viridis', vmin=low, vmax=high, aspect='auto')
        axis.set_xticks(range(len(labels))); axis.set_xticklabels(labels, rotation=90, fontsize=6)
        axis.set_yticks(range(len(labels))); axis.set_yticklabels(labels, fontsize=6)
        for tick, label in zip([*axis.get_xticklabels(), *axis.get_yticklabels()], labels * 2):
            tick.set_color(colours[condition[label]])
        for i, j in zip(*np.where(np.isfinite(ordered) & ~np.eye(len(shown), dtype=bool))):
            axis.text(j, i, f'{ordered[i, j]:.3f}', ha='center', va='center', fontsize=5,
                      color='white' if ordered[i, j] < (low + high) / 2 else 'black')
        axis.set_title(title, fontsize=8)
        fig.colorbar(image, cax=fig.add_subplot(grid[1, 2 * k + 1]))
    fig.suptitle(f'{what}\nclustered by {next(iter(matrices))} ({params["linkage"]} linkage on 1 - score)', fontsize=8)
    return fig, len(samples) - len(shown)

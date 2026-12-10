"""Figure compartment_saddle: the saddle matrix of each map on one shared log2 scale, with the strength the page reads
(strength_product, AA x BB / AB^2, the measure's main reading), each panel titled with the map and the reading (the query
step) it belongs to; hicrun hands it one reading at a time, one job a map."""
from _figure import number


def draw(jobs, params, plt, read):
    import numpy as np
    shown = jobs[:params['max_samples']]
    matrices, strengths = [], []
    for job in shown:
        table = read(job, 'saddle.tsv', raw=True)
        matrices.append(np.array([[float(x) for x in row[1:]] for row in table[1:]]))
        strength = read(job, 'strength.tsv')
        strengths.append(number(strength[0].get('strength_product')) if strength else None)
    logs = [np.log2(np.clip(m, 1e-9, None)) for m in matrices]
    limit = params['color_limit_log2'] or float(np.percentile(np.abs(np.concatenate([m.ravel() for m in logs])), 98))
    fig, axes = plt.subplots(1, len(shown), figsize=(2.6 * len(shown) + 0.8, 3.0), squeeze=False)
    image = None
    for axis, job, m, s in zip(axes[0], shown, logs, strengths):
        image = axis.imshow(m, cmap='RdBu_r', vmin=-limit, vmax=limit, origin='upper')
        reading = getattr(job, 'reading', None)
        axis.set_title(job.label + (f' ({reading})' if reading else '')
                       + (f'\nAA×BB/AB² {s:.3g}' if s is not None else ''), fontsize=7)
        axis.set_xticks([]); axis.set_yticks([])
    fig.colorbar(image, ax=list(axes[0]), shrink=0.8, label='log2 observed / expected')
    return fig, len(jobs) - len(shown)

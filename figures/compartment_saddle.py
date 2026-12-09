"""Figure compartment_saddle: the saddle matrix of each sample on one shared log2 scale, with the strength it reports."""
import math


def draw(jobs, params, plt, read):
    import numpy as np
    shown = jobs[:params['max_samples']]
    matrices, strengths = [], []
    for job in shown:
        table = read(job, 'saddle.tsv', raw=True)
        matrices.append(np.array([[float(x) for x in row[1:]] for row in table[1:]]))
        strength = read(job, 'strength.tsv')
        strengths.append(float(strength[0]['strength']) if strength and strength[0].get('strength') not in ('', 'nan') else None)
    logs = [np.log2(np.clip(m, 1e-9, None)) for m in matrices]
    limit = params['color_limit_log2'] or float(np.percentile(np.abs(np.concatenate([m.ravel() for m in logs])), 98))
    fig, axes = plt.subplots(1, len(shown), figsize=(2.6 * len(shown) + 0.8, 3.0), squeeze=False)
    image = None
    for axis, job, m, s in zip(axes[0], shown, logs, strengths):
        image = axis.imshow(m, cmap='RdBu_r', vmin=-limit, vmax=limit, origin='upper')
        axis.set_title(job.label + (f'\nstrength {s:.2f}' if s is not None else ''), fontsize=7)
        axis.set_xticks([]); axis.set_yticks([])
    fig.colorbar(image, ax=list(axes[0]), shrink=0.8, label='log2 observed / expected')
    return fig, len(jobs) - len(shown)

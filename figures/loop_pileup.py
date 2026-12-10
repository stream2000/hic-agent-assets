"""Figure loop_pileup: the loop pileup of each condition on one shared log2 O/E scale, the log2 ratio of each condition to
the reference beside them, and the center_oe loop_strength reports for each map written on its condition's panel."""

from _figure import number




def draw(jobs, params, plt, read):
    import numpy as np
    job = jobs[0]                     # loop_strength is one job per group: every map of the call in one table
    summary = read(job, 'summary.tsv')
    condition = {r['sample']: (r.get('condition') or r['sample']) for r in summary}
    strength = {r['sample']: number(r.get('center_oe')) for r in summary}
    cells = read(job, 'pileup.tsv')
    offsets = sorted({int(r['offset_x']) for r in cells})
    half = max(abs(o) for o in offsets)
    size = 2 * half + 1
    by_map = {}
    for r in cells:
        m = by_map.setdefault(r['sample'], np.full((size, size), np.nan))
        v = number(r.get('value_aggregate'))
        if v is not None and v > 0:
            m[int(r['offset_y']) + half, int(r['offset_x']) + half] = v
    groups = {}
    for sample in by_map:
        groups.setdefault(condition.get(sample, sample), []).append(sample)
    names = list(groups)
    reference = params['reference'] or names[0]
    if reference not in groups:
        raise ValueError(f'reference {reference!r} is not a condition of the table: {", ".join(names)}')
    names = [reference] + [n for n in names if n != reference]
    shown = names[:params['max_conditions']]
    # a condition's panel: the mean over its maps of each map's aggregate O/E (every map weighs the same)
    mean = {n: np.log2(np.nanmean(np.stack([by_map[s] for s in groups[n]]), axis=0)) for n in shown}
    ratios = {n: mean[n] - mean[reference] for n in shown[1:]}
    limit = params['color_limit_log2'] or float(np.nanmax(np.abs(np.stack(list(mean.values())))))
    ratio_limit = float(np.nanmax(np.abs(np.stack(list(ratios.values()))))) if ratios else 1.0
    resolution = (job.params or {}).get('resolution')
    window = int((job.params or {}).get('center_window') or 3)
    panels = len(shown) + len(ratios)
    fig, axes = plt.subplots(1, panels, figsize=(2.7 * panels + 1.0, 3.2), squeeze=False, layout='constrained')
    axes = list(axes[0])
    extent = [-half - 0.5, half + 0.5, half + 0.5, -half - 0.5]

    def frame(axis, title):
        axis.set_title(title, fontsize=7)
        ticks = [-half, 0, half]
        labels = [f'{t * resolution / 1000:+g} kb' if resolution and t else ('0' if not t else f'{t:+d}') for t in ticks]
        axis.set_xticks(ticks); axis.set_xticklabels(labels, fontsize=6)
        axis.set_yticks(ticks); axis.set_yticklabels(labels, fontsize=6)
        k = window / 2
        axis.add_patch(plt.Rectangle((-k, -k), window, window, fill=False, lw=0.6, color='0.2'))

    image = None
    for axis, name in zip(axes, shown):
        image = axis.imshow(mean[name], cmap='coolwarm', vmin=-limit, vmax=limit, extent=extent, interpolation='nearest')
        values = ', '.join(f'{strength[s]:.2f}' if strength.get(s) is not None else 'n/a' for s in groups[name])
        frame(axis, f'{name} ({len(groups[name])} map{"s" if len(groups[name]) > 1 else ""})\ncenter_oe {values}')
    fig.colorbar(image, ax=axes[:len(shown)], shrink=0.8, label='log2 observed / expected')
    ratio_image = None
    for axis, name in zip(axes[len(shown):], ratios):
        ratio_image = axis.imshow(ratios[name], cmap='RdBu_r', vmin=-ratio_limit, vmax=ratio_limit, extent=extent,
                                  interpolation='nearest')
        frame(axis, f'log2 {name} / {reference}')
    if ratio_image is not None:
        fig.colorbar(ratio_image, ax=axes[len(shown):], shrink=0.8, label='log2 ratio')
    n = next((r.get('n_eligible') for r in summary if r.get('n_eligible')), None)
    if n:
        fig.suptitle(f'{n} loops piled up', fontsize=8)
    return fig, len(names) - len(shown)

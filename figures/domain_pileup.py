"""Figure domain_pileup: the rescaled domain pileup of each condition (the mean of its maps) on one shared log2 O/E scale,
the log2 ratio of each condition to the reference, and domain_oe / flank_oe of each map written on its panel."""

from _figure import number
import warnings




def draw(jobs, params, plt, read):
    import numpy as np
    groups = {}
    for job in jobs:
        groups.setdefault(job.condition or job.label, []).append(job)
    names = list(groups)
    reference = params['reference'] or names[0]
    if reference not in groups:
        raise ValueError(f'reference {reference!r} is not a condition of the jobs: {", ".join(names)}')
    names = [reference] + [n for n in names if n != reference]
    shown = names[:params['max_conditions']]

    def matrix(job):
        cells = read(job, 'pileup.tsv')
        n = max(int(r['row']) for r in cells) + 1
        m = np.full((n, n), np.nan)
        for r in cells:
            v = number(r.get('value'))
            if v is not None and v > 0:
                m[int(r['row']), int(r['col'])] = v
        return m

    with np.errstate(all='ignore'), warnings.catch_warnings():     # the masked near-diagonal band is NaN in every map
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = {n: np.log2(np.nanmean(np.stack([matrix(j) for j in groups[n]]), axis=0)) for n in shown}
    ratios = {n: mean[n] - mean[reference] for n in shown[1:]}
    finite = np.concatenate([m[np.isfinite(m)] for m in mean.values()])
    limit = params['color_limit_log2'] or float(np.percentile(np.abs(finite), 98))
    pooled_ratio = np.concatenate([m[np.isfinite(m)] for m in ratios.values()]) if ratios else np.array([1.0])
    ratio_limit = float(np.percentile(np.abs(pooled_ratio), 98)) or 1.0
    size = next(iter(mean.values())).shape[0]
    flank = float((jobs[0].params or {}).get('rescale_flank') or 1.0)
    edges = [size * flank / (1 + 2 * flank) - 0.5, size * (1 + flank) / (1 + 2 * flank) - 0.5]
    panels = len(shown) + len(ratios)
    fig, axes = plt.subplots(1, panels, figsize=(2.7 * panels + 1.0, 3.2), squeeze=False, layout='constrained')
    axes = list(axes[0])

    def frame(axis, title):
        axis.set_title(title, fontsize=7)
        axis.set_xticks([]); axis.set_yticks([])
        for e in edges:
            axis.axhline(e, color='0.25', lw=0.5, ls='--'); axis.axvline(e, color='0.25', lw=0.5, ls='--')

    image = None
    for axis, name in zip(axes, shown):
        image = axis.imshow(mean[name], cmap='coolwarm', vmin=-limit, vmax=limit, interpolation='nearest')
        bits = []
        for job in groups[name]:
            row = (read(job, 'summary.tsv') or [{}])[0]
            d, f = number(row.get('domain_oe')), number(row.get('flank_oe'))
            bits.append(f'{d:.2f}/{f:.2f}' if d is not None and f is not None else 'n/a')
        frame(axis, f'{name} ({len(groups[name])} map{"s" if len(groups[name]) > 1 else ""})\n'
                    f'domain/flank O/E {", ".join(bits)}')
    fig.colorbar(image, ax=axes[:len(shown)], shrink=0.8, label='log2 observed / expected')
    ratio_image = None
    for axis, name in zip(axes[len(shown):], ratios):
        ratio_image = axis.imshow(ratios[name], cmap='RdBu_r', vmin=-ratio_limit, vmax=ratio_limit, interpolation='nearest')
        frame(axis, f'log2 {name} / {reference}')
    if ratio_image is not None:
        fig.colorbar(ratio_image, ax=axes[len(shown):], shrink=0.8, label='log2 ratio')
    row = (read(jobs[0], 'summary.tsv') or [{}])[0]
    if row.get('n_windows'):
        fig.suptitle(f'{row["n_windows"]} domains piled up, each rescaled with {flank:g} domain length of flank on '
                     'each side', fontsize=8)
    return fig, len(names) - len(shown)

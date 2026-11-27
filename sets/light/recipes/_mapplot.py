"""Figure of region maps for the map family: every map on one shared colour scale, ratio maps on a fixed symmetric
scale, correlation maps on -1..1 (the old plot_region_map's scales). Matplotlib only; reads the pixel tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def to_dense(frame, first, second, binsize, symmetric):
    n1 = -(-(first[2] - first[1] // binsize * binsize) // binsize)
    n2 = -(-(second[2] - second[1] // binsize * binsize) // binsize)
    m = np.full((n1, n2), np.nan)
    i = ((frame.start1.to_numpy() - first[1] // binsize * binsize) // binsize).astype(int)
    j = ((frame.start2.to_numpy() - second[1] // binsize * binsize) // binsize).astype(int)
    ok = (i >= 0) & (i < n1) & (j >= 0) & (j < n2)
    m[i[ok], j[ok]] = frame.value.to_numpy()[ok]
    if symmetric and n1 == n2:
        lower = np.isnan(m) & ~np.isnan(m.T)
        m[lower] = m.T[lower]
    return m


def draw(panels, path, title, kind, limit=1.0):
    """panels: [(label, dense matrix)]. kind: observed (log10, shared scale), oe (log2), ratio (+-limit), pearson."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4), squeeze=False)
    if kind == 'observed':
        values = np.concatenate([np.log10(m[np.isfinite(m) & (m > 0)]) for _, m in panels if np.isfinite(m).any()] or [np.zeros(1)])
        lo, hi = np.percentile(values, [1, 99]) if values.size else (0, 1)
    for ax, (label, m) in zip(axes[0], panels):
        if kind == 'observed':
            with np.errstate(divide='ignore', invalid='ignore'):
                im = ax.imshow(np.log10(m), cmap='Reds', vmin=lo, vmax=hi, interpolation='none')
            unit = 'log10 contacts'
        elif kind == 'oe':
            with np.errstate(divide='ignore', invalid='ignore'):
                im = ax.imshow(np.log2(m), cmap='RdBu_r', vmin=-2, vmax=2, interpolation='none')
            unit = 'log2 O/E'
        elif kind == 'ratio':
            im = ax.imshow(m, cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='none')
            unit = 'log2 ratio'
        else:
            im = ax.imshow(m, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='none')
            unit = 'Pearson r'
        ax.set_title(label, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=unit)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

"""Figure of region maps for the map family: every map on one shared colour scale, ratio maps on a fixed symmetric
scale, correlation maps on -1..1, each drawn square or as a triangle (shape). Matplotlib only; reads the pixel tables.

panel() draws one map on an axis and is also what the region_tracks figure (figures/region_tracks.py) draws with, so a
map looks the same in a call's region_map.png and on a report.

shape square: the region x region matrix as an image (rows top to bottom, as the matrix is stored). shape triangle: the
upper triangle turned 45 degrees with the diagonal at the bottom and genomic position along x (CustardPy
drawTriangleMulti and plotHiCfeature: ndimage.rotate of the matrix; here each pixel is placed at its coordinates, so x
is the position in bp and lines up with tracks drawn below it); the height is the distance between the two bins."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KINDS = {'observed': ('Reds', 'log10 contacts'), 'oe': ('RdBu_r', 'log2 O/E'), 'ratio': ('RdBu_r', 'log2 ratio'),
         'pearson': ('RdBu_r', 'Pearson r')}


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


def shown(m, kind):
    """The values drawn: log10 for observed, log2 for O/E, as they are for a ratio or a correlation."""
    with np.errstate(divide='ignore', invalid='ignore'):
        if kind == 'observed':
            return np.log10(np.where(m > 0, m, np.nan))
        if kind == 'oe':
            return np.log2(np.where(m > 0, m, np.nan))
    return m


def scale(matrices, kind, limit=1.0):
    """(vmin, vmax) shared by every map of a figure: observed the 1st to 99th percentile of the log10 values over all
    maps; O/E -2..2 (log2); a ratio +-limit; a correlation -1..1."""
    if kind == 'observed':
        values = np.concatenate([v[np.isfinite(v)] for v in (shown(m, kind) for m in matrices)] or [np.zeros(1)])
        lo, hi = np.percentile(values, [1, 99]) if values.size else (0, 1)
        return float(lo), float(hi)
    if kind == 'oe':
        return -2.0, 2.0
    if kind == 'ratio':
        return -float(limit), float(limit)
    return -1.0, 1.0


def panel(ax, m, kind, clim, shape='square', start=0, binsize=1, max_distance=None):
    """Draw one map on `ax` (shape square or triangle; triangle: `start` the region's first bin start in bp, `binsize`
    bp, up to `max_distance` bp between the bins, None: the whole triangle). Returns the image for a colour bar."""
    cmap = KINDS.get(kind, KINDS['pearson'])[0]
    values = shown(m, kind)
    if shape == 'square':
        return ax.imshow(values, cmap=cmap, vmin=clim[0], vmax=clim[1], interpolation='none')
    if shape != 'triangle':
        raise ValueError(f'shape is square or triangle, got {shape!r}')
    n = values.shape[0]
    if values.shape != (n, n):
        raise ValueError('a triangle needs one region against itself (region2 empty or the same region)')
    # pixel (i, j) is the square with corners at the bin edges e_i..e_i+1 x e_j..e_j+1; turned 45 degrees its centre
    # sits at x = (pos_i + pos_j) / 2, y = (pos_j - pos_i) / 2: the corner grid is the edges' half-sums and half-differences
    edges = start + binsize * np.arange(n + 1, dtype=float)
    a, b = np.meshgrid(edges, edges, indexing='ij')
    x, y = (a + b) / 2, (b - a) / 2
    upper = np.where(np.triu(np.ones((n, n), dtype=bool)), values, np.nan)
    image = ax.pcolormesh(x, y, np.ma.masked_invalid(upper), cmap=cmap, vmin=clim[0], vmax=clim[1], shading='flat',
                          rasterized=True)
    top = (max_distance or n * binsize) / 2
    ax.set_ylim(0, top)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_yticks([])
    for side in ('left', 'right', 'top'):
        ax.spines[side].set_visible(False)
    return image


def draw(panels, path, title, kind, limit=1.0, shape='square', start=0, binsize=1):
    """panels: [(label, dense matrix)]. kind: observed (log10, shared scale), oe (log2), ratio (+-limit), pearson.
    shape square: the maps side by side; triangle: one above the other, position in Mb along x."""
    clim = scale([m for _, m in panels], kind, limit)
    unit = KINDS.get(kind, KINDS['pearson'])[1]
    if shape == 'triangle':
        fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.4 * len(panels) + 0.6), squeeze=False, sharex=True)
    else:
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4), squeeze=False)
    for ax, (label, m) in zip(axes.ravel(), panels):
        im = panel(ax, m, kind, clim, shape, start, binsize)
        ax.set_title(label, fontsize=9)
        if shape == 'square':
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1e6:g}'))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=unit)
    if shape == 'triangle':
        axes.ravel()[-1].set_xlabel('Mb')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

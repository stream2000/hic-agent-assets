"""Plotting verb: contact maps of a region (pair) and their log2 ratio maps, from the region pixel table.

Reads the pixel table of either format (hic_region_matrix, cooler_region_matrix or condition_region_maps: columns
chrom1 start1 end1 chrom2 start2 end2 value) and, when bound, the ratio table of condition_region_maps. One square
heatmap per map (branch, condition / sample); an intra-region map is drawn symmetric from the stored upper triangle.
Maps: observed values on a log colour scale shared by all panels (matplotlib LogNorm over the panels' finite positive
values), white -> red (CustardPy drawHeatmapSquare colours); O/E on log2 with the fixed range 0.2-5 (Lieberman-Aiden
et al. 2009 Fig. 3 O/E map); Pearson correlation maps (values=pearson) on the fixed range -1 to 1, blue-white-red;
NaN (masked bins) grey. Ratios: blue-white-red on the fixed symmetric range
[-ratio_limit, ratio_limit] in log2 (CustardPy drawSquareRatioPair: vmin -1, vmax 1), the same for every panel."""
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize

from ._common import read_table
from ._limits import DataUnavailable
from ._plotting import CONTACTS, SIGNED, caption, figure, mb_ticks, plt, show

OE_RANGE = (0.2, 5.0)
KEYS = ['branch', 'depth_seed', 'condition', 'sample']


def _load(objs):
    frames = []
    for obj in objs:
        frame = read_table(obj.path)[0] if str(obj.path).endswith('.parquet') else pd.read_csv(
            obj.path, sep='\t', float_precision='round_trip', dtype={'chrom1': str, 'chrom2': str})
        for k in ('sample', 'condition'):
            if k not in frame and (obj.facts or {}).get(k) is not None:
                frame[k] = obj.facts[k]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _grid(part):
    """Dense matrix (rows: first region bins, columns: second region bins) from a pixel table; symmetric for one region."""
    rows = np.sort(part.start1.unique())
    cols = np.sort(part.start2.unique())
    same = part.chrom1.iloc[0] == part.chrom2.iloc[0] and len(np.intersect1d(rows, cols)) > 0
    if same:
        rows = cols = np.union1d(rows, cols)
    step = int((part.end1 - part.start1).max())
    rows = np.arange(rows.min(), rows.max() + step, step)
    cols = np.arange(cols.min(), cols.max() + step, step)
    mat = np.full((len(rows), len(cols)), np.nan)
    i = ((part.start1.to_numpy() - rows[0]) // step).astype(int)
    j = ((part.start2.to_numpy() - cols[0]) // step).astype(int)
    mat[i, j] = part.value.to_numpy(dtype=float)
    if same:
        lower = np.isnan(mat) & ~np.isnan(mat.T)
        mat[lower] = mat.T[lower]
    return mat, rows, cols, step


def _panels(frame):
    keys = [k for k in KEYS if k in frame]
    return keys, list(frame.groupby(keys, sort=False, dropna=False)) if keys else [((), frame)]


def _draw(ax, part, cmap, norm, title):
    mat, rows, cols, step = _grid(part)
    cmap = cmap.copy()
    cmap.set_bad('#cccccc')
    im = ax.imshow(mat, cmap=cmap, norm=norm, interpolation='nearest',
                   extent=(cols[0], cols[-1] + step, rows[-1] + step, rows[0]))
    mb_ticks(ax, cols[0], cols[-1] + step, 'x', n=4)
    mb_ticks(ax, rows[0], rows[-1] + step, 'y', n=4)
    ax.set_title(title, fontsize=8)
    return im


def run(ctx, inputs, params):
    pixels = _load(inputs.get('pixels') or [])
    ratios = _load(inputs.get('ratios') or [])
    if pixels.empty and ratios.empty:
        raise DataUnavailable('region map: no pixel of the region was read (empty pixel and ratio tables)')
    oe = params['values'] == 'oe'
    pearson = params['values'] == 'pearson'
    panels = []
    if not pixels.empty:
        keys, parts = _panels(pixels)
        values = pixels.value.to_numpy(dtype=float)
        if oe:
            norm = LogNorm(*OE_RANGE)
        elif pearson:
            norm = Normalize(-1.0, 1.0)
        else:
            positive = values[np.isfinite(values) & (values > 0)]
            if not len(positive):
                raise DataUnavailable('region map: no positive pixel value to draw')
            norm = LogNorm(positive.min(), positive.max())
        for key, part in parts:
            label = ' '.join(show(v) for v in (key if isinstance(key, tuple) else (key,)) if show(v))
            panels.append((part, SIGNED if pearson else CONTACTS, norm, label))
    if not ratios.empty:
        limit = float(params['ratio_limit'])
        norm_r = Normalize(-limit, limit)
        keys, parts = _panels(ratios)
        for key, part in parts:
            k = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            ref = part.reference_condition.iloc[0] if 'reference_condition' in part else ''
            label = f"log2 {k.get('condition', '')} / {ref} ({k.get('branch', '')})"
            panels.append((part, SIGNED, norm_r, label))
    cols = min(len(panels), 3)
    nrows = -(-len(panels) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()
    last = {}
    for ax, (part, cmap, norm, label) in zip(axes.ravel(), panels):
        last[cmap.name] = (_draw(ax, part, cmap, norm, label), ax)
    for name, (im, ax) in last.items():
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label('Pearson r' if pearson and name == SIGNED.name else
                      ('log2 ratio' if name == SIGNED.name else ('O/E' if oe else 'contacts')), fontsize=7)
    region = pixels if not pixels.empty else ratios
    fig.suptitle(f"{params.get('region') or ''} {params.get('region2') or ''} at "
                 f"{int((region.end1 - region.start1).max())} bp".strip(), fontsize=9)
    caption(fig, 'Maps share one colour scale; grey = masked bin (no balancing weight). Ratio maps: log2((a+p)/(b+p)) '
            f'on a fixed symmetric scale ±{params["ratio_limit"]}.' if not ratios.empty else
            'Maps share one colour scale; grey = masked bin (no balancing weight).')
    data = pd.concat([pixels.assign(layer='map'), ratios.assign(layer='ratio')], ignore_index=True)
    return figure(ctx, params.get('name') or 'region_map', fig, data, params['formats'],
                  facts={'region': params.get('region'), 'region2': params.get('region2')},
                  stats={'panels': len(panels)})

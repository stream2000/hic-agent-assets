"""Plotting verb: contact maps of a region (pair) and their log2 ratio maps, from the region pixel table.

Reads the pixel table of either format (hic_region_matrix, cooler_region_matrix or condition_region_maps: columns
chrom1 start1 end1 chrom2 start2 end2 value) and, when bound, the ratio table of condition_region_maps. One square
heatmap per map (branch, condition / sample); an intra-region map is drawn symmetric from the stored upper triangle.
Maps: observed values on a log colour scale shared by all panels (matplotlib LogNorm over the panels' finite positive
values), white -> red (CustardPy drawHeatmapSquare colours); O/E on log2 with the fixed range 0.2-5 (Lieberman-Aiden
et al. 2009 Fig. 3 O/E map); Pearson correlation maps (values=pearson) on the fixed range -1 to 1, blue-white-red;
Masked bins and unreported pixels grey. Ratios: blue-white-red on the fixed symmetric range
[-ratio_limit, ratio_limit] in log2 (CustardPy drawSquareRatioPair: vmin -1, vmax 1), the same for every panel."""
from functools import partial

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.colors import LogNorm, Normalize
from matplotlib.image import AxesImage

from ._limits import DataUnavailable
from ._plotting import CONTACTS, SIGNED, caption, figure, mb_ticks, plt, show

OE_RANGE = (0.2, 5.0)
KEYS = ['branch', 'depth_seed', 'condition', 'sample']
DRAW_COLUMNS = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'value', *KEYS, 'reference_condition']
BATCH_ROWS = 128 * 1024


def _read_batches(obj, columns=None):
    """Read the evidence columns, or project just the columns needed for drawing."""
    if str(obj.path).endswith('.parquet'):
        with pq.ParquetFile(obj.path) as source:
            selected = None if columns is None else [c for c in source.schema_arrow.names if c in columns]
            if source.metadata.num_rows:
                frames = (pa.Table.from_batches([batch]).to_pandas()
                          for batch in source.iter_batches(batch_size=BATCH_ROWS, columns=selected))
            else:
                frames = (source.read(columns=selected).to_pandas(),)
            yield from _with_labels(obj, frames, columns)
    else:
        usecols = None if columns is None else set(columns).__contains__
        with pd.read_csv(obj.path, sep='\t', float_precision='round_trip',
                         dtype={'chrom1': str, 'chrom2': str}, chunksize=BATCH_ROWS, usecols=usecols) as reader:
            yield from _with_labels(obj, reader, columns)


def _with_labels(obj, frames, columns):
    for frame in frames:
        for key in ('sample', 'condition'):
            if (columns is None or key in columns) and key not in frame and (obj.facts or {}).get(key) is not None:
                frame[key] = obj.facts[key]
        yield frame


def _representative(frame):
    """Keep the dtypes and whether each column was empty or all missing for pandas concat."""
    if frame.empty:
        return frame
    rows = {0}
    for column in frame.columns[frame.iloc[0].isna()]:
        valid = frame[column].notna().to_numpy()
        first = valid.argmax()
        if valid[first]:
            rows.add(first)
    return frame.iloc[sorted(rows)]


class _Layer:
    """A repeatable source of row batches with the same dtypes as concatenating its full inputs."""

    def __init__(self, objects):
        self.sources = []
        for obj in objects:
            samples = [_representative(batch) for batch in _read_batches(obj)]
            sample = _representative(pd.concat(samples, ignore_index=True))
            self.sources.append((obj, sample))
        self.sample = (pd.concat([sample for _, sample in self.sources], ignore_index=True)
                       if self.sources else pd.DataFrame())

    def batches(self, columns=None):
        dtypes = self.sample.dtypes
        if columns is not None:
            dtypes = dtypes[dtypes.index.isin(columns)]
        for obj, sample in self.sources:
            if sample.empty:
                continue
            for batch in _read_batches(obj, columns):
                batch = batch.astype(sample.dtypes.reindex(batch.columns).to_dict(), copy=False)
                yield batch.reindex(columns=dtypes.index).astype(dtypes.to_dict(), copy=False)


def _evidence_batches(pixels, ratios, dtypes):
    for layer, name in ((pixels, 'map'), (ratios, 'ratio')):
        for batch in layer.batches():
            batch['layer'] = name
            yield batch.reindex(columns=dtypes.index).astype(dtypes.to_dict(), copy=False)


class _Panel:
    def __init__(self, same_chrom, reference):
        self.chunks = []
        self.same_chrom = same_chrom
        self.reference = reference
        self.step = 0
        self.starts1 = set()
        self.starts2 = set()

    def append(self, start1, start2, values, step):
        self.chunks.append((start1, start2, values))
        self.step = max(self.step, step)
        self.starts1.update(np.unique(start1))
        self.starts2.update(np.unique(start2))

    def bounds(self):
        rows, cols = self.starts1, self.starts2
        symmetric = self.same_chrom and not rows.isdisjoint(cols)
        if symmetric:
            rows = cols = rows | cols
        step = self.step
        rows = np.arange(min(rows), max(rows) + step, step)
        cols = np.arange(min(cols), max(cols) + step, step)
        return rows, cols, symmetric

    def grid(self, rows, cols, symmetric):
        mat = np.full((len(rows), len(cols)), np.nan)
        for start1, start2, values in self.chunks:
            i = ((start1 - rows[0]) // self.step).astype(int, copy=False)
            j = ((start2 - cols[0]) // self.step).astype(int, copy=False)
            mat[i, j] = values
        if symmetric:
            # Each transpose pair is independent. Copy one row at a time so NumPy only needs a row mask.
            for row, column in zip(mat, mat.T):
                np.copyto(row, column, where=np.isnan(row))
        return mat


def _panels(layer, observed=False):
    keys = [key for key in KEYS if key in layer.sample]
    panels = {}
    low, high = np.inf, -np.inf
    for batch in layer.batches(DRAW_COLUMNS):
        values = batch.value.to_numpy(dtype=float)
        if observed:
            positive = np.isfinite(values) & (values > 0)
            low = min(low, values.min(where=positive, initial=np.inf))
            high = max(high, values.max(where=positive, initial=-np.inf))

        start1, start2 = batch.start1.to_numpy(), batch.start2.to_numpy()
        lengths = batch.end1.to_numpy() - start1
        labels = batch[keys].astype('category')
        codes = labels.apply(lambda column: column.cat.codes)
        groups = (codes.groupby(keys, sort=False).indices.values()
                  if keys else [np.arange(len(batch))])
        # GroupBy indices are ordered within groups. Sort by the first row for interleaved groups.
        for indices in sorted(groups, key=lambda index: index[0]):
            first = indices[0]
            row = batch.iloc[first]
            key = tuple(None if code == -1 else labels[k].cat.categories[code]
                        for k, code in zip(keys, codes.iloc[first]))
            if key not in panels:
                panels[key] = _Panel(row.chrom1 == row.chrom2, row.get('reference_condition', ''))
            panels[key].append(start1[indices], start2[indices], values[indices], int(lengths[indices].max()))
    return keys, panels, low, high


class _PanelImage(AxesImage):
    """Keep only a placeholder between draws. Matplotlib resamples one float64 grid at a time."""

    def __init__(self, ax, grid, **kwargs):
        super().__init__(ax, **kwargs)
        self._grid = grid
        self._placeholder = np.zeros((1, 1))
        self.set_data(self._placeholder)

    def make_image(self, *args, **kwargs):
        self.set_data(self._grid())
        try:
            return super().make_image(*args, **kwargs)
        finally:
            self.set_data(self._placeholder)


def _draw(ax, panel, cmap, norm, title):
    rows, cols, symmetric = panel.bounds()
    step = panel.step
    cmap = cmap.copy()
    cmap.set_bad('#cccccc')
    extent = (cols[0], cols[-1] + step, rows[-1] + step, rows[0])
    im = _PanelImage(ax, partial(panel.grid, rows, cols, symmetric), cmap=cmap, norm=norm,
                     interpolation='nearest', extent=extent)
    ax.set_aspect(plt.rcParams['image.aspect'])
    im.set_extent(extent)
    im.set_clip_path(ax.patch)
    ax.add_image(im)
    mb_ticks(ax, cols[0], cols[-1] + step, 'x', n=4)
    mb_ticks(ax, rows[0], rows[-1] + step, 'y', n=4)
    ax.set_title(title, fontsize=8)
    return im


def run(ctx, inputs, params):
    pixels = _Layer(inputs.get('pixels') or [])
    ratios = _Layer(inputs.get('ratios') or [])
    if pixels.sample.empty and ratios.sample.empty:
        raise DataUnavailable('region map: no pixel of the region was read (empty pixel and ratio tables)')
    oe = params['values'] == 'oe'
    pearson = params['values'] == 'pearson'
    panels = []
    if not pixels.sample.empty:
        _, parts, low, high = _panels(pixels, observed=not (oe or pearson))
        if oe:
            norm = LogNorm(*OE_RANGE)
        elif pearson:
            norm = Normalize(-1.0, 1.0)
        else:
            if not np.isfinite(low):
                raise DataUnavailable('region map: no positive pixel value to draw')
            norm = LogNorm(low, high)
        for key, panel in parts.items():
            label = ' '.join(show(value) for value in key if show(value))
            panels.append((panel, SIGNED if pearson else CONTACTS, norm, label))
        region_step = max(panel.step for panel in parts.values())
    if not ratios.sample.empty:
        limit = float(params['ratio_limit'])
        norm_r = Normalize(-limit, limit)
        keys, parts, _, _ = _panels(ratios)
        for key, panel in parts.items():
            labels = dict(zip(keys, (np.nan if value is None else value for value in key)))
            label = f"log2 {labels.get('condition', '')} / {panel.reference} ({labels.get('branch', '')})"
            panels.append((panel, SIGNED, norm_r, label))
        if pixels.sample.empty:
            region_step = max(panel.step for panel in parts.values())
    cols = min(len(panels), 3)
    nrows = -(-len(panels) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()
    last = {}
    for ax, (panel, cmap, norm, label) in zip(axes.ravel(), panels):
        last[cmap.name] = (_draw(ax, panel, cmap, norm, label), ax)
    for name, (im, ax) in last.items():
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label('Pearson r' if pearson and name == SIGNED.name else
                      ('log2 ratio' if name == SIGNED.name else ('O/E' if oe else 'contacts')), fontsize=7)
    fig.suptitle(f"{params.get('region') or ''} {params.get('region2') or ''} at {region_step} bp".strip(), fontsize=9)
    caption(fig, 'Maps share one colour scale; grey = no balancing weight or no contacts. Ratio maps: log2((a+p)/(b+p)) '
            f'on a fixed symmetric scale ±{params["ratio_limit"]}.' if not ratios.sample.empty else
            'Maps share one colour scale; grey = no balancing weight or no contacts.')
    data = pd.concat([pixels.sample.assign(layer='map'), ratios.sample.assign(layer='ratio')], ignore_index=True)
    return figure(ctx, params.get('name') or 'region_map', fig, data, params['formats'],
                  facts={'region': params.get('region'), 'region2': params.get('region2')},
                  stats={'panels': len(panels)}, batches=_evidence_batches(pixels, ratios, data.dtypes))

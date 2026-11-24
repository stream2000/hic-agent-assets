"""Shared pieces of the plotting verbs: where a figure goes, the lab's colour maps, regions, matrices.

A plotting verb writes three things under result/plots/: <name>.png (and <name>.pdf when asked), and <name>.tsv
(+ the parquet the engine registers): the numbers drawn, one row per point or cell. It reads what other steps
made and nothing reads what it makes, so a plot never changes a measured number or a reuse key.

Colour maps and scales follow the CustardPy 3.5.1 scripts. Each operator's `reference` records its source."""
from __future__ import annotations

import os
import re
from dataclasses import replace

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# Chinese words on figures (titles, captions): Latin from DejaVu Sans, the rest from Noto Sans CJK SC (system font on
# the lab machines; matplotlib falls back glyph by glyph along this list)
matplotlib.rcParams['font.family'] = ['DejaVu Sans', 'Noto Sans CJK SC']
matplotlib.rcParams['axes.unicode_minus'] = False
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ._common import outputs, write_table  # noqa: E402

# PlotModule.py:102 (drawHeatmapSquare default), plotHiCMatrix:15: white -> red for contacts
CONTACTS = LinearSegmentedColormap.from_list('custardpy_contacts', ['#FFFFFF', '#d10a3f'])
# drawSquareRatioPair:78, plotCompartmentGenome:60, plotHiCfeature_module.py:240: blue -> white -> red for signed values
SIGNED = LinearSegmentedColormap.from_list('custardpy_signed', ['#1310cc', '#FFFFFF', '#d10a3f'])
# plotMultiScaleInsulationScore:29, plotHiCfeature_module.py:307: red -> white -> blue for insulation (low = boundary)
INSULATION = LinearSegmentedColormap.from_list('custardpy_insulation', ['#d10a3f', '#FFFFFF', '#1310cc'])
MEGA = 1_000_000
# one colour per condition (the lab's red and blue first), one line style per replicate within it
COLOURS = ['#d10a3f', '#1310cc', '#2a9d8f', '#e9a03b', '#6c4f9e', '#555555', '#8ab17d', '#c06c84']
STYLES = ['-', '--', ':', '-.']


def line_styles(samples):
    """[(sample, condition)] in drawing order -> {sample: {color, linestyle}}: colour by condition, style by the
    sample's place among that condition's samples."""
    conditions, seen, out = [], {}, {}
    for sample, condition in samples:
        if condition not in conditions:
            conditions.append(condition)
        k = seen.setdefault(condition, [])
        if sample not in k:
            k.append(sample)
        out[sample] = {'color': COLOURS[conditions.index(condition) % len(COLOURS)],
                       'linestyle': STYLES[k.index(sample) % len(STYLES)]}
    return out


def region(text):
    """'chr18:10,000,000-14,000,000' -> ('chr18', 10000000, 14000000), 0-based half-open; 'chr18' -> (chr18, 0, None)."""
    m = re.fullmatch(r'\s*([^:\s]+)(?::([\d,_]+)-([\d,_]+))?\s*', text)
    if not m:
        raise ValueError(f'region is written chrom:start-end (e.g. chr18:10,000,000-14,000,000); got {text!r}')
    chrom, start, end = m.groups()
    if start is None:
        return chrom, 0, None
    start, end = (int(x.replace(',', '').replace('_', '')) for x in (start, end))
    if end <= start:
        raise ValueError(f'the end of region must be greater than its start: {text!r}')
    return chrom, start, end


def figure(ctx, name, fig, data, formats, facts=None, stats=None, *, batches=None):
    """Save the figure (one file per format) and the data drawn; the registered file is the data table."""
    note = getattr(fig, 'caption', None)   # a caption under the panels (caption() below): its own band
    note = note and wrap(note, fig.get_figwidth() - 0.3)
    bottom = 0.25 * (note.count('\n') + 1) / fig.get_figheight() + 0.1 / fig.get_figheight() if note else 0
    if fig._suptitle is not None or note:   # the overall title in a band of 0.4 inch above the panels' own titles
        band = 0.4 / fig.get_figheight() if fig._suptitle is not None else 0
        fig.tight_layout(rect=(0, bottom, 1, 1 - band))
        if fig._suptitle is not None:
            fig._suptitle.set(y=1 - band / 4, va='top')
        if note:
            fig.text(0.01, 0.05 / fig.get_figheight(), note, ha='left', va='bottom', fontsize=9)
    dest = replace(ctx, staging=ctx.staging / 'result/plots')
    path = write_table(dest, f'{name}.parquet', data, facts or {}, tsv=True, batches=batches)
    for fmt in formats:
        # no creation date or software stamp: the same data give the same file
        fig.savefig(dest.staging / f'{name}.{fmt}', dpi=150, bbox_inches='tight',
                    metadata={'png': {'Software': None}, 'pdf': {'CreationDate': None, 'Producer': None}}[fmt])
    plt.close(fig)
    files = sorted(f'plots/{name}.{x}' for x in list(formats) + ['tsv'])
    return outputs({'figure': path}, facts={'figure': dict(facts or {}, files=files)},
                   stats=dict(stats or {}, files=files))


def show(value):
    """A table value as a label: '' for a missing one, 0 for 0.0 (a seed or a window read back as float)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def labelled(pairs):
    """'name=value, ...' of the (name, value) pairs that have a value."""
    return ', '.join(f'{k}={show(v)}' for k, v in pairs if show(v))


def wrap(text, inches, size=9):
    """Break text into lines of at most `inches` at `size` pt: a CJK character is about one em wide, other characters
    about half (matplotlib's own wrap breaks only at spaces, which Chinese text has few of)."""
    lines, line, width = [], '', 0.0
    for ch in text:
        w = (1.0 if ord(ch) > 0x2e80 else 0.55) * size / 72
        if width + w > inches and line:
            lines.append(line)
            line, width = '', 0.0
        line += ch
        width += w
    return '\n'.join(lines + [line])


def caption(fig, text):
    """A sentence or two under the panels saying what the marks are (figure() places it)."""
    fig.caption = text


def mb_ticks(ax, start, end, axis='x', n=5):
    """About n ticks in Mb over [start, end], at round positions (steps of 1, 2, 2.5 or 5 times a power of ten bp),
    each labelled with as many decimals as it takes to write its own position exactly. CustardPy
    pltxticks_subplot2grid (PlotModule.py:26-37) puts n+1 ticks at even divisions of the region and labels them with
    one decimal, so a tick at 33.96 Mb read 34.0 (verify-custardpy v4c-1, 11-15: the agent redrew the figure)."""
    from matplotlib.ticker import MaxNLocator
    lo, hi = sorted((float(start), float(end)))
    ticks = MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = ticks[(ticks >= lo - 1e-6) & (ticks <= hi + 1e-6)]
    digits = next((d for d in range(7) if all(abs(round(t / MEGA, d) - t / MEGA) < 1e-9 for t in ticks)), 6)
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(ticks, [f'{t / MEGA:.{digits}f}' for t in ticks])


def shared_mb_ticks(axes, start, end, n=10):
    """One genomic axis for every row of a figure: the same range [start, end] and the same Mb ticks (mb_ticks) on
    each row, so a contact-map triangle and the track rows under it read alike (lead 11-15: the triangle had a tick
    every 2 Mb, the tracks every 1 Mb)."""
    for ax in axes:
        ax.set_xlim(start, end)
        mb_ticks(ax, start, end, n=n)


def fetch(clr, chrom, start, end, balance, scale_to):
    """The region's dense matrix and the factor that scales it as CustardPy's JuicerMatrix("RPM", ...) does
    (HiCmodule.py:37-38: the whole chromosome's matrix summed, scaled to scale_to). The chromosome sum is taken
    from its pixels (the upper triangle; the dense sum counts off-diagonal pixels twice), not from a dense load."""
    end = clr.chromsizes[chrom] if end is None else min(end, int(clr.chromsizes[chrom]))
    mat = clr.matrix(balance=balance).fetch((chrom, start, end))
    total = 0.0
    pixels = clr.matrix(balance=balance, as_pixels=True, join=False)
    lo, hi = clr.extent(chrom)
    step = 2000  # rows of bins per chunk; only memory
    column = 'balanced' if balance else 'count'
    for i in range(lo, hi, step):
        part = pixels[i:min(i + step, hi), lo:hi]
        values = part[column].to_numpy(dtype=float)
        diagonal = (part['bin1_id'] == part['bin2_id']).to_numpy()
        total += 2 * np.nansum(values) - np.nansum(values[diagonal])
    factor = scale_to / total if scale_to else 1.0
    return mat * factor, end, factor

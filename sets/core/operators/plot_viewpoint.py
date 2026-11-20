"""Virtual 4C figure: one panel per value kind (balanced contacts, O/E), one line per sample along the window, the
viewpoint marked; the drawn numbers are the profile rows. Reads viewpoint_profile tables only."""
import pandas as pd

from ._common import read_table
from ._plotting import figure, line_styles, mb_ticks, plt

LABEL = {'observed': 'contacts with the viewpoint (balanced)', 'oe': 'observed / expected'}


def run(ctx, inputs, params):
    tables = [read_table(o.path)[0] for o in inputs['profiles']]
    data = pd.concat(tables, ignore_index=True)
    kinds = [k for k in ('observed', 'oe') if k in set(data['values'])]
    styles = line_styles(list(dict.fromkeys(zip(data['sample'], data['condition']))))
    fig, axes = plt.subplots(len(kinds), 1, figsize=(9, 2.6 * len(kinds)), squeeze=False, sharex=True)
    viewpoint = data.viewpoint.iloc[0]
    vp = int(viewpoint.split(':')[1].split('-')[0])
    for ax, kind in zip(axes[:, 0], kinds):
        part = data[data['values'] == kind]
        for sample, rows in part.groupby('sample', sort=False):
            ax.plot(rows.start + (rows.end - rows.start) / 2, rows.value, label=sample, lw=1, **styles[sample])
        ax.axvline(vp, color='#777777', lw=0.8, ls=':')
        if kind == 'oe':
            ax.axhline(1.0, color='#999999', lw=0.6)
        ax.set_ylabel(LABEL[kind])
        ax.legend(fontsize=7, frameon=False, loc='upper right')
    mb_ticks(axes[-1, 0], int(data.start.min()), int(data.end.max()))
    axes[-1, 0].set_xlabel(f"{data.chrom.iloc[0]} (Mb)")
    fig.suptitle(f'Virtual 4C from {viewpoint}')
    return figure(ctx, params.get('name') or 'viewpoint_profile', fig, data, params.get('formats') or ['png'],
                  facts={'viewpoint': viewpoint})

"""Plotting verb: the P(s) curve of each sample, contact probability against distance on log-log axes.

Reads contact_decay's per-distance curve table (balanced sums and valid pixel counts per region and diagonal) and
log-bins it as the P(s) slope does: cooltools logbin_expected (10 bins per decade by default) and
combine_binned_expected (the regions combined weighted by n_valid). The line drawn is the combined balanced curve
(balanced.avg at each log bin's mean distance), the curve whose least-squares slope over a distance range is the
P(s) slope of decay_slope, so the slope a reader sees on the figure is the slope in the tables. Colour by condition,
line style by replicate order; the distance ranges given (slope_ranges) are shaded. A description: nothing is judged."""
import numpy as np
import pandas as pd
from cooltools.api.expected import combine_binned_expected, logbin_expected

from ._common import read_table
from ._plotting import COLOURS, STYLES, figure, plt


def combined_curve(table, meta, bins_per_decade):
    """The combined log-binned balanced curve of one sample's contact_decay curve table, as contact_decay.slopes
    builds it (same filter: diagonals from ignore_diags up)."""
    bp = int(meta['bin_size'])
    exp = pd.DataFrame({'region1': table.region, 'region2': table.region,
                        'dist': (table.distance_bp // bp).astype(int), 'n_valid': table.n_valid,
                        'balanced.sum': table.balanced_sum, 'count.sum': table.raw_sum})
    exp = exp.loc[exp.dist.ge(int(meta.get('ignore_diags') or 0))]
    try:
        binned, _, _ = logbin_expected(exp, summary_name='balanced.sum', bins_per_order_magnitude=bins_per_decade)
    except ValueError as error:
        if str(error) != 'No objects to concatenate':
            raise
        return pd.DataFrame(columns=['distance_bp', 'probability', 'n_valid'])
    combined, _ = combine_binned_expected(binned)
    combined = combined.sort_values('dist_bin_id')
    return pd.DataFrame({'distance_bp': combined['dist.avg'].to_numpy() * bp,
                         'probability': combined['balanced.avg'].to_numpy(),
                         'n_valid': combined['n_valid'].to_numpy()})


def run(ctx, inputs, params):
    parts = []
    for obj in inputs['curves']:
        table, meta = read_table(obj.path)
        curve = combined_curve(table, meta, int(params['bins_per_decade']))
        curve.insert(0, 'condition', obj.facts.get('condition', table['condition'].iloc[0] if len(table) else ''))
        curve.insert(0, 'sample', obj.facts.get('sample', table['sample'].iloc[0] if len(table) else ''))
        parts.append(curve)
    data = pd.concat(parts, ignore_index=True)
    data = data.loc[data.distance_bp.ge(params['min_distance']) & np.isfinite(data.probability)
                    & data.probability.gt(0)]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    conditions = list(dict.fromkeys(data.condition))
    seen = {}
    for sample, part in data.groupby('sample', sort=False):
        condition = part.condition.iloc[0]
        k = seen.setdefault(condition, [])
        k.append(sample)
        ax.plot(part.distance_bp, part.probability, color=COLOURS[conditions.index(condition) % len(COLOURS)],
                linestyle=STYLES[(len(k) - 1) % len(STYLES)], linewidth=1.2, label=str(sample))
    for lo, hi in params.get('ranges') or []:
        ax.axvspan(float(lo), float(hi), color='grey', alpha=0.10, linewidth=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('genomic distance s (bp)')
    ax.set_ylabel('P(s), balanced contacts per valid pixel')
    ax.legend(fontsize=7)
    shaded = ' (shaded: slope ranges)' if params.get('ranges') else ''
    ax.set_title(f'P(s) curves (balanced, chromosomes combined){shaded}', fontsize=9)
    fig.tight_layout()
    data = data[['sample', 'condition', 'distance_bp', 'probability', 'n_valid']]
    return figure(ctx, params['name'], fig, data, params['formats'], facts={'plot': 'decay_curve'},
                  stats={'n_samples': int(data['sample'].nunique())})

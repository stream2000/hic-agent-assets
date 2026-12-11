"""Figure library_qc: the per-sample QC slide of a Hi-C run from library_batches' samples.tsv: the read pairs the pipeline
QC reports (sequenced, mapped, after duplicates, valid), its rates (mapped, duplicates, valid), the cis and trans shares
of the map's contacts, and the share of cis contacts by distance band; samples grouped by condition."""
from _figure import condition_colours, number


def draw(jobs, params, plt, read):
    import numpy as np
    rows = []
    for job in jobs:                       # one group job: every sample of the call in one table
        rows += read(job, 'samples.tsv')
    order = list(dict.fromkeys(r.get('condition') or r['sample'] for r in rows))
    rows.sort(key=lambda r: (order.index(r.get('condition') or r['sample']), r['sample']))
    shown = rows[:params['max_samples']]
    names = [r['sample'] for r in shown]
    colours = condition_colours(plt, [r.get('condition') or r['sample'] for r in shown])
    x = np.arange(len(shown))
    get = lambda key: np.array([number(r.get(key)) if number(r.get(key)) is not None else np.nan for r in shown])
    total, mapped_f, dup_f, valid = get('pairs_total'), get('mapped_fraction'), get('dup_fraction'), get('valid_pairs')
    mapped = total * mapped_f
    unique = mapped * (1 - dup_f)
    bands = [k for k in (shown[0] if shown else {}) if k.startswith('cis_share_')]
    fig, axes = plt.subplots(2, 2, figsize=(max(8.0, 0.45 * len(shown) * 2 + 2), 6.4), layout='constrained')
    (counts, rates), (cis, distance) = axes
    width = 0.2
    has_qc = np.isfinite(total).any()
    if has_qc:
        for k, (label, values) in enumerate((('sequenced', total), ('mapped', mapped), ('after duplicates', unique),
                                             ('valid', valid))):
            counts.bar(x + (k - 1.5) * width, values / 1e6, width, label=label)
        counts.legend(fontsize=6, frameon=False, ncol=4, loc='upper right')
        for k, (label, values) in enumerate((('mapped', mapped_f), ('duplicates', dup_f),
                                             ('valid', get('valid_fraction')))):
            rates.bar(x + (k - 1) * 0.27, 100 * values, 0.27, label=label)
        rates.legend(fontsize=6, frameon=False, ncol=3, loc='upper right')
        counts.set_ylim(0, np.nanmax(np.r_[total, mapped, unique, valid, 0]) / 1e6 * 1.3 or 1)
    else:
        why = next((r.get('qc_why_empty') for r in shown if r.get('qc_why_empty')), '') or 'no pipeline QC'
        for axis in (counts, rates):
            axis.text(0.5, 0.5, why.split(':')[0], transform=axis.transAxes, ha='center', va='center', fontsize=7,
                      wrap=True, color='0.35')
    counts.set_ylabel('read pairs (millions)', fontsize=7)
    rates.set_ylabel('% (mapped of all; duplicates of mapped;\nvalid of deduplicated)', fontsize=7)
    cis_share = get('cis_fraction')
    cis.bar(x, 100 * cis_share, 0.6, label='cis', color='0.35')
    cis.bar(x, 100 * (1 - cis_share), 0.6, bottom=100 * cis_share, label='trans', color='0.75')
    pairs_cis = get('pairs_cis_fraction')
    if np.isfinite(pairs_cis).any():
        cis.plot(x, 100 * pairs_cis, 'o', ms=3, color='black', label='cis of the deduplicated pairs')
    cis.set_ylabel('% of the map\'s contacts', fontsize=7)
    cis.set_ylim(0, 126)
    cis.legend(fontsize=6, frameon=False, ncol=2, loc='upper right')
    bottom = np.zeros(len(shown))
    shades = plt.get_cmap('viridis')(np.linspace(0.1, 0.9, max(len(bands), 1)))
    for band, shade in zip(bands, shades):
        values = np.nan_to_num(get(band))
        distance.bar(x, 100 * values, 0.6, bottom=bottom, color=shade, label=band.removeprefix('cis_share_'))
        bottom += 100 * values
    distance.set_ylabel('% of cis contacts', fontsize=7)
    distance.set_ylim(0, 126)
    distance.legend(fontsize=6, frameon=False, ncol=3, loc='upper right')
    rates.set_ylim(0, 126)
    for axis in (rates, cis, distance):
        axis.set_yticks(range(0, 101, 20))
    for axis, title in ((counts, 'Read pairs'), (rates, 'Rates'), (cis, 'Cis and trans'), (distance, 'Cis by distance')):
        # the legend inside the panel, in the room left above the bars (a rate near 100 % stays clear of it)
        axis.set_title(title, fontsize=8, loc='left')
        axis.set_xticks(x)
        axis.set_xticklabels(names, rotation=60, ha='right', fontsize=6)
        for label, r in zip(axis.get_xticklabels(), shown):
            label.set_color(colours[r.get('condition') or r['sample']])
        axis.tick_params(axis='y', labelsize=6)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    return fig, len(rows) - len(shown)

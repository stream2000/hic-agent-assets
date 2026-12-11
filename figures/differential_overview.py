"""Figure differential_overview: for each contrast of a differential_contacts call, the MA plot of its tested bin pairs
(M = logFC against A = logCPM, the plot the diffHic User's Guide 1.42.0 reads trends from, section 5.2.1) with the
calls at the FDR coloured, and the genome in overview_bin cells coloured by the mean logFC of the bin pairs in each
(the differential plaid plot of the guide, section 7.5.3: plotDI colours bin pairs by their log-fold change, which
carries the fit's normalisation), the called bin pairs marked."""


def genome_order(chrom):
    name = str(chrom).removeprefix('chr')
    return (0, int(name), '') if name.isdigit() else (1, {'X': 0, 'Y': 1, 'M': 2, 'MT': 2}.get(name, 3), name)


COLUMNS = ['condition', 'reference_condition', 'chrom1', 'start1', 'chrom2', 'start2', 'end1', 'end2', 'logFC', 'logCPM',
           'direction']


def draw(jobs, params, plt, read):
    import numpy as np
    import pandas as pd                # a genome-wide table holds a million bin pairs and more: read the columns used
    frames = [pd.read_csv(job.out / 'bin_pairs.tsv', sep='\t', usecols=COLUMNS) for job in jobs]
    table = pd.concat(frames, ignore_index=True)
    contrasts = {key: rows for key, rows in table.groupby(['condition', 'reference_condition'], sort=False)}
    names = list(contrasts)[:params['max_contrasts']]
    size = params['overview_bin']
    fig, axes = plt.subplots(len(names), 2, figsize=(13, 5.6 * len(names)), squeeze=False, layout='constrained',
                             width_ratios=[1, 1.25])
    colours = {'increased': '#c0392b', 'decreased': '#2e6fb5'}
    for (ma, overview), key in zip(axes, names):
        rows = contrasts[key]
        logfc, logcpm = rows['logFC'].to_numpy(float), rows['logCPM'].to_numpy(float)
        direction = rows['direction'].astype(str).to_numpy()
        rest = ~np.isin(direction, list(colours))
        ma.scatter(logcpm[rest], logfc[rest], s=2, color='0.65', lw=0, rasterized=True,
                   label=f'not at the FDR ({rest.sum():,})')
        for name, colour in colours.items():
            pick = direction == name
            ma.scatter(logcpm[pick], logfc[pick], s=6, color=colour, lw=0, label=f'{name} ({pick.sum():,})')
        ma.axhline(0, color='0.3', lw=0.6)
        ma.set_xlabel('A: average abundance (log2 CPM)', fontsize=7)
        ma.set_ylabel(f'M: log2 fold change, {key[0]} / {key[1]}', fontsize=7)
        ma.legend(fontsize=6, frameon=False, markerscale=2)
        ma.set_title(f'{key[0]} over {key[1]}: {len(rows):,} bin pairs tested', fontsize=8, loc='left')
        # the genome overview: each chromosome's span in cells, laid end to end in genome order
        ends = pd.concat([rows[['chrom1', 'end1']].set_axis(['chrom', 'end'], axis=1),
                          rows[['chrom2', 'end2']].set_axis(['chrom', 'end'], axis=1)]).groupby('chrom')['end'].max()
        ends = {str(c): int(e) for c, e in ends.items()}
        order = sorted(ends, key=genome_order)
        offset, at = {}, 0
        for c in order:
            offset[c] = at
            at += -(-ends[c] // size)
        n = at
        i = rows['chrom1'].astype(str).map(offset).to_numpy(int) + rows['start1'].to_numpy(np.int64) // size
        j = rows['chrom2'].astype(str).map(offset).to_numpy(int) + rows['start2'].to_numpy(np.int64) // size
        trans = (rows['chrom1'].astype(str) != rows['chrom2'].astype(str)).to_numpy()
        layout = params['overview'] if params['overview'] != 'auto' else ('genome' if trans.mean() >= 0.1 else 'distance')
        ok = np.isfinite(logfc)
        called = {name: direction == name for name in colours}
        if layout == 'genome':           # chromosome by chromosome, cis and trans: the guide's plaid plot of the genome
            shape, (y, x) = (n, n), (i, j)
            cells = [(i, j), (j, i)]
        else:                            # position along the genome (x) by distance (y, log): the cis bin pairs
            dist = np.abs(rows['start2'].to_numpy(np.int64) - rows['start1'].to_numpy(np.int64))
            low = max(float(np.min(dist[~trans & (dist > 0)])) if (~trans & (dist > 0)).any() else size, 1.0)
            edges = np.geomspace(low, max(float(dist[~trans].max()) if (~trans).any() else size * 10, low * 10),
                                 params['distance_bins'] + 1)
            d = np.clip(np.searchsorted(edges, np.maximum(dist, low), side='right') - 1, 0, params['distance_bins'] - 1)
            middle = rows['chrom1'].astype(str).map(offset).to_numpy(int) + (
                (rows['start1'].to_numpy(np.int64) + rows['start2'].to_numpy(np.int64)) // 2) // size
            ok &= ~trans
            for name in called:
                called[name] &= ~trans
            shape, (y, x) = (params['distance_bins'], n), (d, middle)
            cells = [(d, middle)]
        total, count = np.zeros(shape), np.zeros(shape)
        for a_, b_ in cells:
            np.add.at(total, (a_[ok], b_[ok]), logfc[ok])
            np.add.at(count, (a_[ok], b_[ok]), 1)
        with np.errstate(all='ignore'):
            mean = np.where(count > 0, total / count, np.nan)
        finite = np.abs(mean[np.isfinite(mean)])
        limit = params['color_limit'] or (float(np.percentile(finite, 98)) if finite.size else 1.0) or 1.0
        image = overview.imshow(mean, cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest',
                                aspect='equal' if layout == 'genome' else 'auto',
                                origin='upper' if layout == 'genome' else 'lower')
        for name, pick in called.items():
            overview.scatter(x[pick], y[pick], s=7, facecolors='none', edgecolors=colours[name] if layout != 'genome'
                             else 'black', lw=0.5)
            if layout == 'genome':
                overview.scatter(y[pick], x[pick], s=7, facecolors='none', edgecolors='black', lw=0.5)
        middles = [offset[c] + (-(-ends[c] // size)) / 2 for c in order]
        labels = [c.removeprefix('chr') for c in order]
        for c in order[1:]:
            overview.axvline(offset[c] - 0.5, color='0.4', lw=0.3)
            if layout == 'genome':
                overview.axhline(offset[c] - 0.5, color='0.4', lw=0.3)
        overview.set_xticks(middles); overview.set_xticklabels(labels, fontsize=5, rotation=90)
        if layout == 'genome':
            overview.set_yticks(middles); overview.set_yticklabels(labels, fontsize=5)
            what = f'mean log2 fold change in {size / 1e6:g} Mb cells, cis and trans; rings: bin pairs called at the FDR'
        else:
            ticks = [k for k in range(params['distance_bins'] + 1) if k % 3 == 0]
            overview.set_yticks([k - 0.5 for k in ticks])
            overview.set_yticklabels([f'{edges[k] / 1e6:.2g} Mb' for k in ticks], fontsize=5)
            overview.set_ylabel('distance between the anchors', fontsize=7)
            what = (f'cis bin pairs: mean log2 fold change by position ({size / 1e6:g} Mb) and distance; rings: called '
                    'at the FDR (red increased, blue decreased)' + (f'; {int(trans.sum()):,} trans pairs not drawn'
                                                                   if trans.any() else ''))
        overview.set_title(what, fontsize=8, loc='left')
        fig.colorbar(image, ax=overview, shrink=0.7).set_label('mean log2 fold change', fontsize=7)
    return fig, len(contrasts) - len(names)

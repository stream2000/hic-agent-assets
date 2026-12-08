"""class_contact_change: how cis contacts change between two conditions, read by A/B class pair (Johnstone et al.
2020, Fig. 2C / S4: mean contact maps, tumour/normal log2 fold change, read with normal and with tumour compartment
assignments), on every chosen chromosome.

Inputs: maps: [{label, path, group}] cooler URIs with each sample's condition; classes: {name: path} one or more
class tracks (chrom/start/end/<class_column>; A where > 0, B where < 0), e.g. a reference and a condition baseline.
Params: chroms, plot_chrom, weight, ignore_diags (None = the map's balancing value), class_column, reference, condition.

Chromosomes are read in parallel over the job's processes (each chromosome's numbers are its own; the results are
put together in chromosome order). Each map and chromosome: the balanced cis matrix divided by its own per-diagonal mean (O/E), so maps of different depth
are on one scale. Per condition: the mean O/E matrix over its maps (each map weighted the same). log2FC = log2(mean O/E
of condition / mean O/E of reference), per pixel.
Outputs:
- blocks.tsv: per class track, class pair (A-A, B-B, A-B) and scope (genome = the pixels of every chromosome together,
  or one chromosome): mean and median log2FC, fraction of pixels with log2FC > 0, pixels;
- per_sample.tsv: per map and class track, genome-wide (pixels of every chromosome pooled): mean O/E in A-A, B-B and
  A-B pixels and (A-A + B-B) / (2 A-B); per_sample_by_chrom.tsv the same per chromosome;
- log2fc.png / log2fc.npz: the log2FC matrix of plot_chrom with each class track drawn along it."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, chromosome_parts, name_map, read_job, select_chroms, weight_ignore_diags, write_result


def diagonal_oe(M, ignore):
    n = M.shape[0]
    OE = np.full_like(M, np.nan)
    for d in range(ignore, n):
        diag = np.diagonal(M, d)
        mean = np.nanmean(diag) if np.isfinite(diag).any() else np.nan
        if not np.isfinite(mean) or mean <= 0:
            continue
        idx = np.arange(n - d)
        OE[idx, idx + d] = diag / mean
        OE[idx + d, idx] = diag / mean
    return OE


def class_vector(path, column, chrom_name, bins):
    t = pd.read_csv(path, sep='\t')
    t['chrom'] = t.chrom.astype(str)
    mapping = name_map(t.chrom.unique(), [chrom_name])
    t = t[t.chrom.isin([k for k, v in mapping.items() if v == chrom_name])].copy()
    t['chrom'] = chrom_name
    merged = bins.merge(t[['chrom', 'start', 'end', column]], on=['chrom', 'start', 'end'], how='left')
    v = merged[column].to_numpy(float)
    return np.where(v > 0, 1, np.where(v < 0, -1, 0))


def block_masks(cls):
    a, b = cls == 1, cls == -1
    return {'A-A': np.outer(a, a), 'B-B': np.outer(b, b), 'A-B': np.outer(a, b) | np.outer(b, a)}


def chromosome(job, chrom, ignore, classes_in, p):
    """(blocks rows, per-sample rows, lfc, bins, class vectors) for one chromosome."""
    maps = job['inputs']['maps']
    first = cooler.Cooler(maps[0]['path'])
    bins = first.bins().fetch(chrom)[['chrom', 'start', 'end']].reset_index(drop=True)
    bins['chrom'] = bins.chrom.astype(str)
    n = len(bins)
    triu = np.triu(np.ones((n, n), bool), k=ignore)
    classes = {name: class_vector(path, p['class_column'], chrom, bins) for name, path in classes_in.items()}
    masks = {name: block_masks(cls) for name, cls in classes.items()}
    sums, counts, per_sample = {}, {}, []
    for item in maps:
        clr = cooler.Cooler(item['path'])
        M = clr.matrix(balance=p['weight']).fetch(chrom).astype(float)
        OE = diagonal_oe(M, ignore)
        g = item.get('group', '')
        finite = np.isfinite(OE)
        sums[g] = sums.get(g, np.zeros((n, n))) + np.where(finite, OE, 0.0)
        counts[g] = counts.get(g, np.zeros((n, n))) + finite
        for name, bm in masks.items():
            row = {'sample': item['label'], 'condition': g, 'classes_from': name, 'chrom': chrom}
            for block, m in bm.items():
                sel = m & triu & finite
                row[f'{block}_sum'] = float(OE[sel].sum())
                row[f'{block}_n'] = int(sel.sum())
            per_sample.append(row)
    ref, cond = p['reference'], p['condition']
    for g in (ref, cond):
        if g not in sums:
            raise ValueError(f'no maps of condition {g!r} (groups: {list(sums)})')
    with np.errstate(invalid='ignore', divide='ignore'):
        lfc = np.log2((sums[cond] / counts[cond]) / (sums[ref] / counts[ref]))
    lfc[~np.isfinite(lfc)] = np.nan
    values = {}
    for name, bm in masks.items():
        for block, m in bm.items():
            v = lfc[m & triu]
            values[(name, block)] = v[np.isfinite(v)]
    return values, per_sample, lfc, bins, classes


def _chromosome_task(task):
    """chromosome() for one task; the full log2FC matrix is returned only for the plotted chromosome."""
    job, chrom, ignore, classes_in, p, keep_matrix = task
    values, rows, lfc, bins, classes = chromosome(job, chrom, ignore, classes_in, p)
    return values, rows, (lfc if keep_matrix else None), bins, classes


def block_row(name, block, scope, vals):
    return {'classes_from': name, 'block': block, 'scope': scope,
            'mean_log2fc': float(vals.mean()) if vals.size else np.nan,
            'median_log2fc': float(np.median(vals)) if vals.size else np.nan,
            'fraction_up': float((vals > 0).mean()) if vals.size else np.nan, 'pixels': int(vals.size)}


def finish(rows):
    for row in rows:
        for block in ('A-A', 'B-B', 'A-B'):
            row[f'{block}_OE'] = row[f'{block}_sum'] / row[f'{block}_n'] if row[f'{block}_n'] else np.nan
        row['segregation_ratio'] = (row['A-A_OE'] + row['B-B_OE']) / (2 * row['A-B_OE'])
    return rows


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    maps = job['inputs']['maps']
    first = cooler.Cooler(maps[0]['path'])
    chroms = select_chroms(first, p['chroms'])
    ignore = weight_ignore_diags(first, p['weight']) if p.get('ignore_diags') is None else int(p['ignore_diags'])
    plot_chrom = chroms[0] if p.get('plot_chrom') in (None, 'first') else select_chroms(first, [p['plot_chrom']])[0]
    all_values, per_chrom, plot = {}, [], None
    nproc = max(1, min(int(job.get('nproc', 1)), len(chroms)))
    tasks = [(job, chrom, ignore, job['inputs']['classes'], p, chrom == plot_chrom) for chrom in chroms]
    if nproc > 1:
        # chromosomes are independent: each is read in its own spawned worker (a fresh interpreter, as _hic.balance_with),
        # and the results come back in chromosome order, so the tables are those of the serial loop
        import multiprocess
        with multiprocess.get_context('spawn').Pool(nproc) as pool:
            results = pool.map(_chromosome_task, tasks, chunksize=1)
    else:
        results = map(_chromosome_task, tasks)
    for chrom, (values, rows, lfc, bins, classes) in zip(chroms, results):
        per_chrom += rows
        for key, v in values.items():
            all_values.setdefault(key, []).append(v)
        if chrom == plot_chrom:
            plot = (lfc, bins, classes)
    parts = chromosome_parts(chroms, map_names=first.chromnames)
    primary = next(iter(parts))
    blocks = []
    for (name, block), values in all_values.items():
        for part, members in parts.items():
            selected = [v for c, v in zip(chroms, values) if c in members]
            blocks.append(dict(block_row(name, block, 'genome' if part == primary else 'part',
                                         np.concatenate(selected)), part=part))
        blocks.extend(block_row(name, block, c, v) for c, v in zip(chroms, values))
    pd.DataFrame(blocks).to_csv(out / 'blocks.tsv', sep='\t', index=False, float_format='%.6g')
    by_chrom = pd.DataFrame(finish([dict(r) for r in per_chrom]))
    by_chrom.to_csv(out / 'per_sample_by_chrom.tsv', sep='\t', index=False, float_format='%.6g')
    sum_cols = [c for c in by_chrom.columns if c.endswith('_sum') or c.endswith('_n')]
    scoped = by_chrom.assign(part=by_chrom.chrom.map({c: part for part, members in parts.items() for c in members}))
    groups = ['part', 'sample', 'condition', 'classes_from']
    scoped = scoped.groupby(groups, sort=False)[sum_cols].sum().reset_index()
    scoped = pd.DataFrame(finish(scoped.to_dict('records')))
    columns = [*groups, 'A-A_OE', 'B-B_OE', 'A-B_OE', 'segregation_ratio', 'A-A_n', 'B-B_n', 'A-B_n']
    scoped[columns].to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.6g')
    scoped.loc[scoped.part.eq(primary), columns].to_csv(out / 'per_sample.tsv', sep='\t', index=False, float_format='%.6g')
    lfc, bins, classes = plot
    n = len(bins)
    ref, cond = p['reference'], p['condition']
    np.savez_compressed(out / 'log2fc.npz', log2fc=lfc.astype('float32'), starts=bins.start.to_numpy(), chrom=plot_chrom)
    files = {}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        k = len(classes)
        fig = plt.figure(figsize=(7, 7 + 0.35 * k))
        gs = fig.add_gridspec(k + 1, 2, height_ratios=[0.35] * k + [7], width_ratios=[20, 1], hspace=0.05, wspace=0.05)
        for i, (name, cls) in enumerate(classes.items()):
            ax = fig.add_subplot(gs[i, 0])
            ax.imshow(cls[None, :], aspect='auto', cmap='bwr', vmin=-1, vmax=1, interpolation='nearest')
            ax.set_yticks([0]); ax.set_yticklabels([name], fontsize=7); ax.set_xticks([])
        ax = fig.add_subplot(gs[k, 0])
        lim = np.nanpercentile(np.abs(lfc), 98) if np.isfinite(lfc).any() else 1
        im = ax.imshow(lfc, cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
        ticks = np.linspace(0, n - 1, 6).astype(int)
        ax.set_xticks(ticks); ax.set_xticklabels([f'{bins.start[t] / 1e6:.0f}' for t in ticks])
        ax.set_yticks(ticks); ax.set_yticklabels([f'{bins.start[t] / 1e6:.0f}' for t in ticks])
        ax.set_xlabel(f'{plot_chrom} (Mb)')
        ax.set_title(f'log2 mean O/E {cond} / {ref}, {plot_chrom}', fontsize=9)
        fig.colorbar(im, cax=fig.add_subplot(gs[k, 1]))
        fig.savefig(out / 'log2fc.png', dpi=110, bbox_inches='tight')
        files['plot'] = out / 'log2fc.png'
    except Exception:  # the numbers stand without the picture
        files = {}
    n_maps = {g: int(sum(1 for m in maps if m.get('group') == g)) for g in {m.get('group', '') for m in maps}}
    facts = {'chroms': chroms, 'plot_chrom': plot_chrom, 'maps_per_condition': n_maps, 'ignore_diags': ignore,
             'class_tracks': list(job['inputs']['classes']), 'seconds': timer.seconds()}
    write_result(job, tables={'blocks': out / 'blocks.tsv', 'per_sample': out / 'per_sample.tsv',
                              'per_sample_by_chrom': out / 'per_sample_by_chrom.tsv', 'parts': out / 'parts.tsv'},
                 files={**files, 'matrix': out / 'log2fc.npz'}, facts=facts)


if __name__ == '__main__':
    main()

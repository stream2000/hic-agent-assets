"""compartment_profiles: the E1 tracks of several samples along one chromosome, one row each, grouped by condition
(Johnstone et al. 2020 Fig. 2A: chr6 PC1 of tissues and cell lines), with the baseline on top when given.

Inputs: tracks: [{label, path, group}] E1 tables; reference (optional): a baseline track.
Params: chrom ('first' = the first chromosome with values), column, start, end (bp; null = whole chromosome).
Outputs: profiles.tsv (bins x samples, the column per sample), profiles.png (A > 0 red, B < 0 blue)."""
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['column']
    items = list(job['inputs']['tracks'])
    chrom = p['chrom']
    if chrom in (None, 'first'):   # the first chromosome of the first track that has values
        t0 = pd.read_csv(items[0]['path'], sep='\t', usecols=['chrom', col])
        chrom = str(t0.loc[t0[col].notna(), 'chrom'].iloc[0])
    want = str(chrom).lower().replace('chr', '')
    if job['inputs'].get('reference'):
        items = [{'label': 'baseline', 'path': job['inputs']['reference'], 'group': 'baseline'}] + items
    frames = []
    groups = {}
    for item in items:
        t = pd.read_csv(item['path'], sep='\t', usecols=['chrom', 'start', 'end', col])
        t = t[t.chrom.astype(str).str.lower().str.replace('chr', '') == want]
        if p.get('start') is not None:
            t = t[t.end > int(p['start'])]
        if p.get('end') is not None:
            t = t[t.start < int(p['end'])]
        frames.append(t.set_index('start')[col].rename(item['label']))
        groups[item['label']] = item.get('group', '')
    wide = pd.concat(frames, axis=1).sort_index()
    wide.to_csv(out / 'profiles.tsv', sep='\t', float_format='%.5g')
    files = {}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order = sorted(wide.columns, key=lambda c: (list(dict.fromkeys(groups.values())).index(groups[c]), c))
    fig, axes = plt.subplots(len(order), 1, figsize=(10, 0.42 * len(order) + 0.8), sharex=True)
    axes = np.atleast_1d(axes)
    x = wide.index.to_numpy() / 1e6
    for ax, label in zip(axes, order):
        y = wide[label].to_numpy(float)
        lim = np.nanmax(np.abs(y)) if np.isfinite(y).any() else 1
        ax.fill_between(x, 0, np.where(y > 0, y, 0), color='#c0392b', linewidth=0, step='mid')
        ax.fill_between(x, 0, np.where(y < 0, y, 0), color='#2e6fb7', linewidth=0, step='mid')
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])
        group = groups[label]
        ylabel = f'{label}\n{group}' if group and group != label else label
        ax.set_ylabel(ylabel, rotation=0, ha='right', va='center', fontsize=6)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel(f'chr{want} (Mb)')
    fig.savefig(out / 'profiles.png', dpi=110, bbox_inches='tight')
    files['plot'] = out / 'profiles.png'
    facts = {'chrom': chrom, 'samples': order, 'bins': int(len(wide)), 'seconds': timer.seconds()}
    write_result(job, tables={'profiles': out / 'profiles.tsv'}, files=files, facts=facts)


if __name__ == '__main__':
    main()

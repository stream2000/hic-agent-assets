"""compartment_profiles: the E1 tracks of several samples along one chromosome, or every chromosome side by side
(chrom genome; CustardPy plotCompartmentGenome), one row each, grouped by condition (Johnstone et al. 2020 Fig. 2A: chr6
PC1 of tissues and cell lines), with the baseline on top when given.

Inputs: tracks: [{label, path, group}] E1 tables; reference (optional): a baseline track.
Params: chrom ('first' = the first chromosome with values; 'genome' = every chromosome with values in the first track,
in its order), column, start, end (bp; null = whole chromosome; one chromosome only).
Outputs: profiles.tsv (bins x samples: chrom, start, the column per sample), profiles.png (A > 0 red, B < 0 blue; the
labels in their condition's colour)."""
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
    t0 = pd.read_csv(items[0]['path'], sep='\t', usecols=['chrom', col])
    with_values = list(dict.fromkeys(t0.loc[t0[col].notna(), 'chrom'].astype(str)))
    if not with_values:
        raise ValueError(f'the first track has no {col} values')
    genome = str(chrom).lower() == 'genome'
    if genome and (p.get('start') is not None or p.get('end') is not None):
        raise ValueError('start= and end= cut one chromosome; chrom genome draws every chromosome whole')
    if chrom in (None, 'first'):   # the first chromosome of the first track that has values
        chrom = with_values[0]
    key = lambda c: str(c).lower().replace('chr', '')
    wanted = [key(c) for c in with_values] if genome else [key(chrom)]
    if job['inputs'].get('reference'):
        items = [{'label': 'baseline', 'path': job['inputs']['reference'], 'group': 'baseline'}] + items
    frames = []
    groups = {}
    for item in items:
        t = pd.read_csv(item['path'], sep='\t', usecols=['chrom', 'start', 'end', col])
        t = t[t.chrom.astype(str).map(key).isin(wanted)].copy()
        if p.get('start') is not None:
            t = t[t.end > int(p['start'])]
        if p.get('end') is not None:
            t = t[t.start < int(p['end'])]
        t['chrom'] = t.chrom.astype(str).map(key)
        frames.append(t.set_index(['chrom', 'start'])[col].rename(item['label']))
        groups[item['label']] = item.get('group', '')
    wide = pd.concat(frames, axis=1)
    wide = wide.loc[sorted(wide.index, key=lambda i: (wanted.index(i[0]), i[1]))]
    names = {key(c): c for c in with_values if key(c) in wanted} | {k: k for k in wanted if k not in map(key, with_values)}
    wide.rename(index=names, level=0).to_csv(out / 'profiles.tsv', sep='\t', float_format='%.5g')
    files = {}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    conditions = list(dict.fromkeys(groups.values()))
    order = sorted(wide.columns, key=lambda c: (conditions.index(groups[c]), c))
    colours = {g: plt.get_cmap('tab10')(k % 10) for k, g in enumerate(g for g in conditions if g not in ('', 'baseline'))}
    fig, axes = plt.subplots(len(order), 1, figsize=(14 if genome else 10, 0.42 * len(order) + 0.8), sharex=True)
    axes = np.atleast_1d(axes)
    # one x axis: each chromosome after the previous one (genome), in Mb
    ends = {c: float(np.max([s for cc, s in wide.index if cc == c])) for c in wanted}
    offsets, at = {}, 0.0
    for c in wanted:
        offsets[c] = at
        at += ends[c] + (1e6 if genome else 0)
    x = np.array([(offsets[c] + s) / 1e6 for c, s in wide.index])
    breaks = np.array([k > 0 and wide.index[k][0] != wide.index[k - 1][0] for k in range(len(wide))])
    for ax, label in zip(axes, order):
        y = wide[label].to_numpy(float)
        y = np.where(breaks, np.nan, y)              # no fill across a chromosome boundary
        lim = np.nanmax(np.abs(y)) if np.isfinite(y).any() else 1
        ax.fill_between(x, 0, np.where(y > 0, y, 0), color='#c0392b', linewidth=0, step='mid')
        ax.fill_between(x, 0, np.where(y < 0, y, 0), color='#2e6fb7', linewidth=0, step='mid')
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])
        group = groups[label]
        ylabel = f'{label}\n{group}' if group and group != label else label
        ax.set_ylabel(ylabel, rotation=0, ha='right', va='center', fontsize=6, color=colours.get(group, 'black'))
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        if genome:
            for c in wanted[1:]:
                ax.axvline((offsets[c] - 0.5e6) / 1e6, color='0.75', lw=0.4)
    if genome:
        axes[-1].set_xticks([(offsets[c] + ends[c] / 2) / 1e6 for c in wanted])
        axes[-1].set_xticklabels([names[c] for c in wanted], fontsize=6, rotation=90)
        axes[-1].set_xlabel('chromosome')
    else:
        axes[-1].set_xlabel(f'{names[wanted[0]]} (Mb)')
    fig.savefig(out / 'profiles.png', dpi=110, bbox_inches='tight')
    files['plot'] = out / 'profiles.png'
    facts = {'chrom': 'genome' if genome else chrom, 'chroms': [names[c] for c in wanted], 'samples': order,
             'bins': int(len(wide)), 'seconds': timer.seconds()}
    write_result(job, tables={'profiles': out / 'profiles.tsv'}, files=files, facts=facts)


if __name__ == '__main__':
    main()

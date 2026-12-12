"""Draw the class tracks and condition contrast stored together in log2fc.npz."""


def draw(jobs, params, plt, read):
    import numpy as np
    job, = jobs
    with np.load(job.out / 'log2fc.npz', allow_pickle=False) as data:
        lfc, starts, chrom = data['log2fc'], data['starts'], str(data['chrom'])
        # Earlier jobs saved the matrix alone. Never substitute class assignments from the current input files.
        names = data['class_names'] if 'class_names' in data else []
        classes = data['classes'] if len(names) else []
    k = len(names)
    fig = plt.figure(figsize=(7, 7 + 0.35 * k))
    gs = fig.add_gridspec(k + 1, 2, height_ratios=[0.35] * k + [7], width_ratios=[20, 1], hspace=0.05, wspace=0.05)
    for i, name in enumerate(names):
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(classes[i][None, :], aspect='auto', cmap='bwr', vmin=-1, vmax=1, interpolation='nearest')
        ax.set_yticks([0])
        ax.set_yticklabels([name], fontsize=7)
        ax.set_xticks([])
    ax = fig.add_subplot(gs[k, 0])
    lim = np.nanpercentile(np.abs(lfc), 98) if np.isfinite(lfc).any() else 1
    im = ax.imshow(lfc, cmap='RdBu_r', vmin=-(lim or 1), vmax=lim or 1, interpolation='nearest')
    ticks = np.unique(np.linspace(0, len(starts) - 1, 6).astype(int))
    labels = [f'{starts[t] / 1e6:.0f}' for t in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f'{chrom} (Mb)')
    title = f'log2 mean O/E {job.params["condition"]} / {job.params["reference"]}, {chrom}'
    if not k:
        title += '\nClass tracks unavailable in this earlier log2fc.npz'
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, cax=fig.add_subplot(gs[k, 1]))
    return fig, 0 if k else len(job.inputs.get('classes') or {})

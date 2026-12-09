"""Figure insulation_profile: the mean insulation track around the sites, one line per condition, one panel per site set."""


def draw(jobs, params, plt, read):
    rows = [row for job in jobs for row in read(job, 'profile.tsv') if row.get('mean') not in ('', 'nan', None)]
    sets = list(dict.fromkeys(row['set'] for row in rows))
    shown = sets[:params['max_sets']]
    fig, axes = plt.subplots(1, max(1, len(shown)), figsize=(4.2 * max(1, len(shown)), 3.6), squeeze=False, sharey=True)
    for axis, name in zip(axes[0], shown):
        series = {}
        for row in rows:
            if row['set'] == name:
                series.setdefault(row.get('condition') or row['sample'], {}).setdefault(float(row['offset_bp']), []).append(float(row['mean']))
        for label, points in series.items():
            xs = sorted(points)
            axis.plot(xs, [sum(points[x]) / len(points[x]) for x in xs], lw=1.3, label=label)
        axis.axvline(0, color='0.6', lw=0.6)
        axis.set(title=str(name), xlabel='offset from the site centre (bp)')
        axis.grid(alpha=0.25, lw=0.5)
    axes[0][0].set_ylabel('mean insulation')
    axes[0][0].legend(fontsize=7, frameon=False)
    return fig, len(sets) - len(shown)

"""Figure region_tracks: the region's contact map of each condition (contact_map, or contact_map_ratio with its log2
ratio to the reference), drawn as triangles one above the other, and under them, on the same position, one row per
track the session computed on maps of those conditions (insulation, CustardPy insulation, E1, DRF, DI), one line a
sample coloured by its condition. The maps are drawn by the map family's own plotting (recipes/_mapplot.py panel), as
in the call's region_map.png."""
import json

import _mapplot as P
from _figure import DASHES, condition_colours, number



def maps_of(job, read, ratio):
    """(kind, [(title, condition, matrix, 'map'|'ratio')], chrom, start, binsize) of the map job: contact_map's maps,
    or contact_map_ratio's reference, conditions and (ratio) each condition's log2 ratio."""
    import numpy as np
    is_ratio = (job.out / 'ratios.tsv').is_file()
    rows = read(job, 'ratios.tsv' if is_ratio else 'pixels.tsv')
    if not rows:
        raise ValueError('the map table has no pixels')
    if str((job.params or {}).get('region')).lower() == 'genome':
        raise ValueError('region genome: a whole-genome map has no region tracks')
    if rows[0]['chrom1'] != rows[0]['chrom2'] or (job.params or {}).get('region2') not in (None, '', job.params.get('region')):
        raise ValueError('a region pair (region2) has no tracks under it')
    binsize = int(rows[0]['end1']) - int(rows[0]['start1'])
    starts = [int(r[k]) for r in rows for k in ('start1', 'start2')]
    start = min(starts)
    n = (max(starts) - start) // binsize + 1

    def matrix(selected, column):
        m = np.full((n, n), np.nan)
        for r in selected:
            v = number(r.get(column))
            i, j = (int(r['start1']) - start) // binsize, (int(r['start2']) - start) // binsize
            m[i, j] = m[j, i] = v if v is not None else np.nan
        return m

    if not is_ratio:
        kind = (job.params or {}).get('values') or 'observed'
        by_map = {}
        for r in rows:
            by_map.setdefault((r['map'], r.get('condition') or r['map']), []).append(r)
        return kind, [(cond, cond, matrix(selected, 'value'), 'map') for (_, cond), selected in by_map.items()], \
            rows[0]['chrom1'], start, binsize
    kind = rows[0]['values']
    reference = rows[0]['reference_condition']
    by_condition = {}
    for r in rows:
        by_condition.setdefault(r['condition'], []).append(r)
    panels = [(reference, reference, matrix(next(iter(by_condition.values())), 'value_b'), 'map')]
    panels += [(c, c, matrix(selected, 'value_a'), 'map') for c, selected in by_condition.items()]
    if ratio:
        for c, selected in by_condition.items():
            m = matrix(selected, 'value')
            panels.append((f'log2 {c} / {reference} (median {np.nanmedian(m[np.triu_indices(n)]):+.3f})', c, m, 'ratio'))
    return kind, panels, rows[0]['chrom1'], start, binsize


def _derived(job):
    """Whether the job read a map another job made (an equal-depth draw, a half) rather than the registered map."""
    source = (job.inputs or {}).get('map') if isinstance(job.inputs, dict) else None
    return isinstance(source, str) and '/jobs/' in source


def track_series(spec, read, chrom, lo, hi, samples):
    """([(sample, condition, xs, ys, note)], samples without a run) of one track measure on the region. samples:
    {sample: condition} of the maps the figure draws. Every sample gets one series, from one of its runs: on its
    registered map before a drawn copy, with the parameter set most of the samples' runs share (so the lines compare),
    else its first run; a run with other settings is noted on its line."""
    runs = []                         # (sample, condition, job, params key, rows)
    for job in spec['jobs']:
        if not (job.out / spec['file']).is_file():
            continue
        by_sample = {}
        for r in read(job, spec['file']):
            if r.get('chrom') != chrom or int(r['end']) <= lo or int(r['start']) >= hi:
                continue
            by_sample.setdefault(r.get('sample') or job.label, []).append(r)
        key = json.dumps(job.params or {}, sort_keys=True, default=str)
        for sample, rows in by_sample.items():
            condition = samples.get(sample) or (rows[0].get('condition') if rows else None) or job.condition
            if samples and sample not in samples:
                continue
            runs.append((sample, condition, job, key, rows))
    counts = {}
    for sample, _, job, key, _ in runs:
        if not _derived(job):
            counts.setdefault(key, set()).add(sample)
    common = max(counts, key=lambda k: len(counts[k])) if counts else None
    series = []
    for sample in dict.fromkeys(r[0] for r in runs):
        mine = [r for r in runs if r[0] == sample]
        mine.sort(key=lambda r: (_derived(r[2]), r[3] != common))
        _, condition, job, key, rows = mine[0]
        points = sorted(((int(r['start']) + int(r['end'])) / 2, number(r.get(spec['column']))) for r in rows)
        note = [] if key == common or common is None else ['other settings']
        if _derived(job):
            note.append('drawn map')
        series.append((sample, condition or sample, [x for x, _ in points],
                       [y if y is not None else float('nan') for _, y in points], ', '.join(note)))
    missing = [x for x in samples if x not in {r[0] for r in series}]
    return series, missing


def draw(jobs, params, plt, read, tracks):
    import numpy as np
    job = jobs[0]                  # one job per group: every condition's map of the call in one table
    kind, panels, chrom, start, binsize = maps_of(job, read, params['ratio'])
    maps = [p for p in panels if p[3] == 'map'][:params['max_maps']]
    ratios = [p for p in panels if p[3] == 'ratio'][:max(0, params['max_maps'] - 1)]
    left_out = len(panels) - len(maps) - len(ratios)
    clim = P.scale([m for _, _, m, _ in maps], kind)
    ratio_clim = P.scale([], 'ratio', float((job.params or {}).get('ratio_limit') or 1.0))
    unit = P.KINDS[kind][1]
    p = job.params or {}
    title = (f'{p.get("region") or chrom}, {binsize:,} bp bins, values {kind}'
             + (', equal depth' if p.get('equal_depth') else ''))
    conditions = list(dict.fromkeys(c for _, c, _, _ in maps))
    colours = condition_colours(plt, conditions)

    end = start + binsize * maps[0][2].shape[0]
    # the samples of the maps drawn: a merged map's members (maps.tsv), with the conditions the call's inputs give
    samples = {}
    if (job.out / 'maps.tsv').is_file():
        for r in read(job, 'maps.tsv'):
            for x in str(r.get('members') or '').split(','):
                if x.strip():
                    samples[x.strip()] = job.conditions.get(x.strip()) or r.get('condition') or x.strip()
    samples = samples or {x: c for x, c in job.conditions.items() if c in conditions}
    rows = []
    for measure, spec in (tracks or {}).items():
        series, missing = track_series(spec, read, chrom, start, end, samples)
        if series:
            order = {c: k for k, c in enumerate(conditions)}
            series.sort(key=lambda x: (order.get(x[1], len(order)), x[0]))
            rows.append((spec.get('label') or measure, series[:params['max_samples']], missing))
    drawn = {x[0]: x[1] for _, series, _ in rows for x in series}
    depth = max([sum(1 for c in drawn.values() if c == name) for name in set(drawn.values())] or [0])
    heights = [1.6] * (len(maps) + len(ratios)) + [0.9] * len(rows) + ([0.16 * (depth + 1) + 0.1] if rows else [])
    fig = plt.figure(figsize=(8.5, sum(heights) + 0.7), layout='constrained')
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights, width_ratios=[40, 1])
    first, plotted = None, []
    for k, (label, _, m, what) in enumerate(maps + ratios):
        axis = fig.add_subplot(grid[k, 0], sharex=first)
        first = first or axis
        plotted.append(axis)
        image = P.panel(axis, m, 'ratio' if what == 'ratio' else kind, ratio_clim if what == 'ratio' else clim,
                        'triangle', start, binsize, params['max_distance'])
        axis.set_title(label, fontsize=7, loc='left')
        axis.tick_params(labelbottom=False, labelsize=6)
        fig.colorbar(image, cax=fig.add_subplot(grid[k, 1])).set_label('log2 ratio' if what == 'ratio' else unit,
                                                                       fontsize=6)
    styles, legend = {}, {}
    for k, (label, series, missing) in enumerate(rows, start=len(maps) + len(ratios)):
        axis = fig.add_subplot(grid[k, 0], sharex=first)
        plotted.append(axis)
        for sample, condition, xs, ys, note in series:
            if sample not in styles:          # one style a sample in every track: its condition's colour, a dash per replicate
                n = sum(1 for c in styles.values() if c[0] == condition)
                styles[sample] = (condition, DASHES[n % len(DASHES)])
            line, = axis.plot(xs, ys, lw=0.9, color=colours.get(condition, '0.3'), ls=styles[sample][1])
            legend.setdefault(sample, line)
            if note:
                axis.annotate(f'{sample}: {note}', (xs[-1], ys[-1]), fontsize=5, color=line.get_color(),
                              xytext=(2, 0), textcoords='offset points')
        axis.axhline(0, color='0.6', lw=0.4)
        axis.set_ylabel(label, fontsize=6)
        if missing:
            axis.text(0.005, 0.97, 'no run on ' + ', '.join(missing), transform=axis.transAxes, fontsize=5,
                      va='top', color='0.35')
        axis.tick_params(labelbottom=False, labelsize=6)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    if legend:
        # one legend for every track, a column per condition headed by its name
        columns = [[s for s in legend if styles[s][0] == c] for c in dict.fromkeys(styles[s][0] for s in legend)]
        depth = max(len(c) for c in columns)
        blank = plt.Line2D([], [], lw=0)
        handles, labels = [], []
        for column in columns:
            handles += [blank] + [legend[s] for s in column] + [blank] * (depth - len(column))
            labels += [styles[column[0]][0]] + column + [''] * (depth - len(column))
        box = fig.add_subplot(grid[len(heights) - 1, 0])
        box.axis('off')
        box.legend(handles, labels, loc='center', ncol=len(columns), fontsize=6, frameon=False, handlelength=2.5)
    last = plotted[-1]
    last.tick_params(labelbottom=True)
    last.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v / 1e6:g}'))
    last.set_xlabel(f'{chrom} (Mb)', fontsize=7)
    first.set_xlim(start, end)
    fig.suptitle(title, fontsize=8)
    return fig, left_out

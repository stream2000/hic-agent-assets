"""Figure region_tracks: the contact map of each condition at one region or several (contact_map, or contact_map_ratio with
its log2 ratio to the reference), drawn as triangles one above the other, and under them, on the same position, one row
per track the session computed on maps of those conditions (insulation, CustardPy insulation, E1, DRF, DI), one line a
sample coloured by its condition. Several regions (the calls of one measure with the same settings at other loci:
`across: [region]`) are columns side by side, each row one condition in every column, on one colour scale. The maps
are drawn by the map family's own plotting (figures/_mapplot.py panel), as in the call's region_map.png."""
import json

import _mapplot as P
from _figure import DASHES, condition_colours, number



def maps_of(job, read, params):
    """(kind, [(title, condition, matrix, 'map'|'ratio', binsize, row)], chrom, start, binsize) of the map job:
    contact_map's maps (one a condition, or one a library with units='samples': then titled `<condition>: <library>`),
    or contact_map_ratio's reference, conditions and (params ratio) each condition's log2 ratio, drawn readable
    (ratio_panel). `row` is what a figure of several regions lines up: the map's label where a condition has several
    maps, else the condition."""
    import numpy as np
    is_ratio = (job.out / 'ratios.tsv').is_file()
    rows = read(job, 'ratios.tsv' if is_ratio else 'pixels.tsv')
    if not rows:
        raise ValueError('the map table has no pixels')
    if str((job.params or {}).get('region')).lower() == 'genome':
        raise ValueError('region genome: a whole-genome map has no region tracks')
    if rows[0]['chrom1'] != rows[0]['chrom2'] or (job.params or {}).get('region2') not in (None, '', job.params.get('region')):
        raise ValueError('a region pair (region2) has no tracks under it')
    if (job.out / 'axes.tsv').is_file():
        axis = read(job, 'axes.tsv')[0]
        binsize = int(axis['bin_size'])
        start = int(axis['start']) // binsize * binsize
        n = -(-(int(axis['end']) - start) // binsize)
    else:  # Legacy jobs recorded only the nonempty pixels.
        binsize = int(job.params.get('resolution') or int(rows[0]['end1']) - int(rows[0]['start1']))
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
        several = {c for c in (cond for _, cond in by_map) if sum(1 for _, x in by_map if x == c) > 1}
        # a map of one library names it (rep1 and rep2 told apart); a condition's merged map is the condition
        named = lambda name, cond: cond in several or (name != cond and not str(name).startswith('merged_'))
        return kind, [(f'{cond}: {name}' if named(name, cond) else cond, cond, matrix(selected, 'value'), 'map', binsize,
                       name if named(name, cond) else cond) for (name, cond), selected in by_map.items()], \
            rows[0]['chrom1'], start, binsize
    kind = rows[0]['values']
    reference = rows[0]['reference_condition']
    by_condition = {}
    for r in rows:
        by_condition.setdefault(r['condition'], []).append(r)
    panels = [(reference, reference, matrix(next(iter(by_condition.values())), 'value_b'), 'map', binsize, reference)]
    panels += [(c, c, matrix(selected, 'value_a'), 'map', binsize, c) for c, selected in by_condition.items()]
    if params['ratio']:
        for c, selected in by_condition.items():
            m, size, how = ratio_panel(job, params, matrix(selected, 'value_a'), matrix(selected, 'value_b'),
                                       matrix(selected, 'value'), binsize)
            median = np.nanmedian(m[np.triu_indices(m.shape[0])])
            panels.append((f'log2 {c} / {reference} (median {median:+.3f}{how})', c, m, 'ratio', size, c))
    return kind, panels, rows[0]['chrom1'], start, binsize


def ratio_panel(job, params, a, b, value, binsize):
    """(matrix, bin size, what was done) of one condition's log2 ratio as the figure draws it. With the defaults: a pixel
    where either map has no contacts is left blank (ratio_mask zero), the maps are merged to at most `ratio_bins` bins
    across the region before the ratio (ratio_layer auto: mean of each block of pixels, the pseudocount of the call
    added after), and the ratio is smoothed by the median of each ratio_smooth x ratio_smooth square of pixels unless
    the call smoothed it already (then preserve the table at its own resolution). ratio_layer 1, ratio_smooth 1 and
    ratio_mask none draw the call's own log2 ratio, pixel by pixel."""
    import numpy as np
    n = a.shape[0]
    p = job.params or {}
    layer = params['ratio_layer']
    k = max(1, -(-n // int(params['ratio_bins']))) if str(layer) == 'auto' else max(1, int(layer))
    filtered = int(p.get('median_filter') or 1)
    if filtered > 1:
        # Recomputing a coarse ratio from value_a/value_b would undo the measure's median filter.
        k = 1
    smooth = int(params['ratio_smooth']) if filtered <= 1 else 1
    mask = params['ratio_mask'] == 'zero'
    empty = (a == 0) | (b == 0) if mask else None
    if k == 1:
        m = np.where(empty, np.nan, value) if mask else value
    else:
        if mask:
            a, b = np.where(empty, np.nan, a), np.where(empty, np.nan, b)
        whole = -(-n // k) * k
        pad = lambda m: np.pad(m, ((0, whole - n), (0, whole - n)), constant_values=np.nan)
        block = lambda m: pad(m).reshape(whole // k, k, whole // k, k)
        pseudo = float(p.get('pseudocount') if p.get('pseudocount') is not None else 1.0)
        with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore', RuntimeWarning)
            a, b = np.nanmean(block(a), axis=(1, 3)), np.nanmean(block(b), axis=(1, 3))
            m = np.log2((a + pseudo) / (b + pseudo))
    if smooth > 1:
        m = nan_median(m, smooth)
    size = k * binsize
    notes = []
    if k > 1:
        unit = f'{size / 1000:g} kb' if size >= 1000 else f'{size} bp'
        notes.append(f'{unit} bins, ratio of block means')
    if filtered > 1:
        notes.append(f'table median {filtered}x{filtered}')
    if smooth > 1:
        notes.append(f'median of {smooth}x{smooth}')
    if mask:
        notes.append('empty pixels blank')
    how = ''.join(f', {note}' for note in notes)
    return m, size, how


def nan_median(m, size):
    """The median of each size x size square of pixels around a pixel (blank pixels left out; a blank stays blank)."""
    import warnings
    import numpy as np
    h = size // 2
    padded = np.pad(m, h, constant_values=np.nan)
    stack = np.stack([padded[i:i + m.shape[0], j:j + m.shape[1]] for i in range(size) for j in range(size)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out = np.nanmedian(stack, axis=0)
    return np.where(np.isnan(m), np.nan, out)


def loop_lists(features, samples, choice):
    """{sample: [(chrom1, mid1, chrom2, mid2)]} of the registered loop calls of the samples (`features`: {sample:
    {role: path}}): `choice` auto takes each sample's first list (HiCCUPS before Mustache), a role name that list,
    none no list."""
    out = {}
    if choice == 'none':
        return out
    for sample in samples:
        roles = (features or {}).get(sample) or {}
        names = sorted(roles, key=lambda r: (not r.startswith('hiccups'), r))
        name = names[0] if choice == 'auto' and names else choice if choice in roles else None
        if name:
            out[sample] = read_loops(roles[name])
    return out


def read_loops(path):
    """[(chrom1, mid1, chrom2, mid2)] of a loop list: HiCCUPS bedpe or Mustache tsv (the first six columns are the
    two anchors; a header or comment line is skipped)."""
    import gzip
    found = []
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as handle:
        for line in handle:
            cells = line.rstrip('\n').split('\t')
            if len(cells) < 6 or line.startswith('#'):
                continue
            try:
                x1, x2, y1, y2 = (float(cells[k]) for k in (1, 2, 4, 5))
            except ValueError:
                continue
            found.append((_chrom(cells[0]), (x1 + x2) / 2, _chrom(cells[3]), (y1 + y2) / 2))
    return found


def _chrom(name):
    name = str(name)
    return name if name.startswith('chr') else 'chr' + name


def mark_loops(axis, loops, chrom, lo, hi):
    """Each loop of the region as a black ring at its pixel of the triangle (x = the anchors' mean, y = half their
    distance; black on either colour of the map) and its two anchors as ticks on the base line. Returns the number
    drawn."""
    x, y, anchors = [], [], []
    for c1, m1, c2, m2 in loops:
        if c1 != _chrom(chrom) or c2 != _chrom(chrom) or not (lo <= min(m1, m2) and max(m1, m2) <= hi):
            continue
        x.append((m1 + m2) / 2)
        y.append(abs(m2 - m1) / 2)
        anchors += [m1, m2]
    if x:
        axis.scatter(x, y, s=24, facecolors='none', edgecolors='black', linewidths=0.8, zorder=3)
        axis.plot(anchors, [0] * len(anchors), '|', color='0.1', ms=5, mew=0.7, zorder=3, clip_on=False)
    return len(x)


def _derived(job):
    """Whether the job read a map another job made (an equal-depth draw, a half) rather than the registered map."""
    source = (job.inputs or {}).get('map') if isinstance(job.inputs, dict) else None
    return isinstance(source, str) and '/jobs/' in source


def track_series(spec, read, chrom, lo, hi, samples):
    """([(sample, condition, xs, ys, note, call)], samples without a run) of one track measure on the region. samples:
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
            if sample not in samples:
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
                       [y if y is not None else float('nan') for _, y in points], ', '.join(note), job.call))
    missing = [x for x in samples if x not in {r[0] for r in series}]
    return series, missing


def samples_of(job, read, conditions):
    """{sample: condition} of the maps a job drew: a merged map's members (maps.tsv), with the conditions the call's
    inputs give; else the call's maps of the conditions drawn."""
    samples = {}
    if (job.out / 'maps.tsv').is_file():
        for r in read(job, 'maps.tsv'):
            for x in str(r.get('members') or '').split(','):
                if x.strip():
                    samples[x.strip()] = job.conditions.get(x.strip()) or r.get('condition') or x.strip()
    return samples or {x: c for x, c in job.conditions.items() if c in conditions}


def locus(job, many):
    """A column's name: the call's label (the reading, a name such as a gene) and its region, or the region."""
    region = (job.params or {}).get('region') or ''
    return f'{job.reading}: {region}' if many and job.reading else region


def draw(jobs, params, plt, read, tracks, features=None):
    import numpy as np
    loci = jobs[:params['max_loci']]          # one job a region: every condition's map of the call in one table
    left_out = len(jobs) - len(loci)
    columns = []
    for job in loci:
        kind, panels, chrom, start, binsize = maps_of(job, read, params)
        maps = [p for p in panels if p[3] == 'map']
        ratios = [p for p in panels if p[3] == 'ratio']
        columns.append(dict(job=job, kind=kind, maps=maps, ratios=ratios, chrom=chrom, start=start, binsize=binsize,
                            end=start + binsize * panels[0][2].shape[0]))
    kind = columns[0]['kind']
    # one row a condition (its map), then one a ratio, in the order the first locus gives them; capped by max_maps
    # one row a map (a condition, or a library with units='samples') and one a ratio, in the first locus's order
    map_rows = list(dict.fromkeys(p[5] for c in columns for p in c['maps']))
    ratio_rows = list(dict.fromkeys(p[5] for c in columns for p in c['ratios']))
    left_out += sum(1 for c in columns for p in c['maps'] if p[5] not in map_rows[:params['max_maps']])
    left_out += sum(1 for c in columns for p in c['ratios'] if p[5] not in ratio_rows[:params['max_maps']])
    map_rows, ratio_rows = map_rows[:params['max_maps']], ratio_rows[:params['max_maps']]
    clim = P.scale([p[2] for c in columns for p in c['maps'] if p[5] in map_rows], kind)
    of_row = {p[5]: p[1] for c in columns for p in c['maps'] + c['ratios']}        # a row's condition
    conditions = list(dict.fromkeys(of_row[r] for r in map_rows))
    first = loci[0]
    ratio_clim = P.scale([], 'ratio', float((first.params or {}).get('ratio_limit') or 1.0))
    unit = P.KINDS[kind][1]
    p = first.params or {}
    many = len(columns) > 1
    title = (('' if many else f'{p.get("region") or columns[0]["chrom"]}, ') + f'{columns[0]["binsize"]:,} bp bins, values {kind}'
             + (', equal depth' if p.get('equal_depth') else ''))
    colours = condition_colours(plt, conditions)

    # the track rows: per locus, each track measure's series on its region
    labels, per_column, loops_drawn = [], [], set()
    for c in columns:
        samples = samples_of(c['job'], read, conditions)
        c['samples'] = samples
        c['loops'] = loop_lists(features, samples, params['loops'])
        found = {}
        for measure, spec in (tracks or {}).items():
            spec = {**spec, 'jobs': [j for j in spec['jobs'] if j.dataset == c['job'].dataset]}
            series, missing = track_series(spec, read, c['chrom'], c['start'], c['end'], samples)
            if series:
                order = {name: k for k, name in enumerate(conditions)}
                series.sort(key=lambda x: (order.get(x[1], len(order)), x[0]))
                label = spec.get('label') or measure
                found[label] = (series[:params['max_samples']], missing)
                labels.append(label)
        per_column.append(found)
    labels = list(dict.fromkeys(labels))
    drawn = {x[0]: x[1] for found in per_column for series, _ in found.values() for x in series}
    depth = max([sum(1 for c in drawn.values() if c == name) for name in set(drawn.values())] or [0])
    map_height = 1.6 if not many else 1.4
    heights = ([map_height] * (len(map_rows) + len(ratio_rows)) + [0.9] * len(labels)
               + ([0.16 * (depth + 1) + 0.1] if labels else []))
    width = 8.5 if not many else max(8.5, 3.6 * len(columns) + 0.6)
    fig = plt.figure(figsize=(width, sum(heights) + 0.7 + (0.2 if many else 0)), layout='constrained')
    grid = fig.add_gridspec(len(heights), len(columns) + 1, height_ratios=heights, width_ratios=[40] * len(columns) + [1])
    styles, legend = {}, {}
    map_image = ratio_image = None
    calls = set()
    for k, c in enumerate(columns):
        first_axis, plotted = None, []
        rows = [(name, 'map') for name in map_rows] + [(name, 'ratio') for name in ratio_rows]
        for r, (name, what) in enumerate(rows):
            axis = fig.add_subplot(grid[r, k], sharex=first_axis)
            first_axis = first_axis or axis
            plotted.append(axis)
            found = next((x for x in c['maps' if what == 'map' else 'ratios'] if x[5] == name), None)
            head = (locus(c['job'], True) + '\n') if many and r == 0 else ''
            if found is None:
                axis.set_title(head + f'{name}: no map', fontsize=7, loc='left')
                axis.axis('off')
                continue
            image = P.panel(axis, found[2], 'ratio' if what == 'ratio' else kind, ratio_clim if what == 'ratio' else clim,
                            'triangle', c['start'], found[4], params['max_distance'])
            if c['job'].call is not None:
                calls.add(c['job'].call)
            axis.set_xlim(c['start'], c['end'])
            mine = {x: l for x, l in c['loops'].items() if what == 'ratio' or x == name or c['samples'].get(x) == name}
            marked = mark_loops(axis, [l for ls in mine.values() for l in ls], c['chrom'], c['start'], c['end'])
            if marked:
                loops_drawn.add(name)
            if what == 'ratio':
                ratio_image = image
            else:
                map_image = image
            label = found[0].replace(' (median', '\n(median') if many else found[0]    # a narrow column: two lines
            axis.set_title(head + label, fontsize=7, loc='left')
            axis.tick_params(labelbottom=False, labelsize=6)
        for r, label in enumerate(labels, start=len(rows)):
            axis = fig.add_subplot(grid[r, k], sharex=first_axis)
            plotted.append(axis)
            series, missing = per_column[k].get(label, ([], []))
            sources = {}
            for sample, condition, xs, ys, note, call in series:
                if call is not None:
                    sources.setdefault(call, []).append(sample)
                if sample not in styles:     # one style a sample in every track: its condition's colour, a dash per replicate
                    n = sum(1 for s in styles.values() if s[0] == condition)
                    styles[sample] = (condition, DASHES[n % len(DASHES)])
                line, = axis.plot(xs, ys, lw=0.9, color=colours.get(condition, '0.3'), ls=styles[sample][1])
                legend.setdefault(sample, line)
                if note:
                    axis.annotate(f'{sample}: {note}', (xs[-1], ys[-1]), fontsize=5, color=line.get_color(),
                                  xytext=(2, 0), textcoords='offset points')
            if sources:
                calls.update(sources)
                caption = ', '.join(f'call {call}' + (f' ({", ".join(names)})' if len(sources) > 1 else '')
                                    for call, names in sources.items())
                axis.set_title(caption, loc='right', fontsize=6)
            axis.axhline(0, color='0.6', lw=0.4)
            if k == 0:
                axis.set_ylabel(label, fontsize=6)
            if missing:
                axis.text(0.005, 0.97, 'no run on ' + ', '.join(missing), transform=axis.transAxes, fontsize=5,
                          va='top', color='0.35')
            axis.tick_params(labelbottom=False, labelsize=6)
            for side in ('top', 'right'):
                axis.spines[side].set_visible(False)
        last = plotted[-1]
        last.tick_params(labelbottom=True)
        last.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v / 1e6:g}'))
        last.set_xlabel(f'{c["chrom"]} (Mb)', fontsize=7)
        first_axis.set_xlim(c['start'], c['end'])
    # one colour bar a scale, in the last column: the maps' beside the map rows, the ratios' beside the ratio rows
    if map_image is not None:
        fig.colorbar(map_image, cax=fig.add_subplot(grid[0, len(columns)])).set_label(unit, fontsize=6)
    if ratio_image is not None:
        fig.colorbar(ratio_image, cax=fig.add_subplot(grid[len(map_rows), len(columns)])).set_label('log2 ratio',
                                                                                                    fontsize=6)
    if legend:
        # one legend for every track, a column per condition headed by its name
        groups = [[s for s in legend if styles[s][0] == c] for c in dict.fromkeys(styles[s][0] for s in legend)]
        tallest = max(len(g) for g in groups)
        blank = plt.Line2D([], [], lw=0)
        handles, names = [], []
        for group in groups:
            handles += [blank] + [legend[s] for s in group] + [blank] * (tallest - len(group))
            names += [styles[group[0]][0]] + group + [''] * (tallest - len(group))
        box = fig.add_subplot(grid[len(heights) - 1, :len(columns)])
        box.axis('off')
        box.legend(handles, names, loc='center', ncol=len(groups), fontsize=6, frameon=False, handlelength=2.5)
    if loops_drawn:
        title += '; rings: registered loop calls of the maps\' samples, ticks: their anchors'
    fig.suptitle(title, fontsize=8)
    # The standalone report shows the saved PNG, including where its tracks came from.
    caption = ['Calls ' + ', '.join(map(str, sorted(calls)))] if len(calls) > 1 else []
    if len(loci) == 1 and first.call is not None:
        caption.append(f'To include tracks computed later, run hic figure render region_tracks {first.call}')
    if caption:
        fig.supxlabel('  ·  '.join(caption), fontsize=7)
    return fig, {'left_out': left_out, 'calls': sorted(calls)}

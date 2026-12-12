"""Figure compartment_saddle: one saddle a condition, the reference condition first (the mean of its maps' saddle O/E,
on one shared log2 scale; E1 quantile bins from B to A on both axes), the strength the page reads (strength_product,
AA x BB / AB^2) of every map beside them, a dot a map, and, where the measure wrote by_chrom.tsv, the strength of each
chromosome of each map under them, in genome order. A query that reads compartment strength on several class sets gives
one row a class set, the main reading first, each named by what it answers (the definition's `readings:`); class sets
it does not name (the held-out ones) are left out and named under the figure. panels=map draws each map's own saddle
instead of the conditions'."""
import textwrap
import warnings

from _figure import DASHES, condition_colours, number


def saddle(job, read):
    import numpy as np
    table = read(job, 'saddle.tsv', raw=True)
    values = [[number(x) for x in row[1:]] for row in table[1:]]
    return np.array([[np.nan if v is None else v for v in row] for row in values], dtype=float)


def genome_order(chrom):
    """chr1 ... chr22, then X, Y, M, then the rest by name."""
    name = str(chrom).removeprefix('chr')
    return (0, int(name), '') if name.isdigit() else (1, {'X': 0, 'Y': 1, 'M': 2, 'MT': 2}.get(name, 3), name)


def ordered_conditions(jobs, given):
    """The conditions of the jobs, the reference first: `given`, else the reference of the query that ran them, else
    the first in call order."""
    names = list(dict.fromkeys(job.condition or job.label for job in jobs))
    reference = given or next((j.query.get('reference') for j in jobs if (j.query or {}).get('reference')), None)
    return ([reference] if reference in names else []) + [n for n in names if n != reference]


def frame(axis, n, first):
    """E1 quantile bins from B to A on both axes, the two ends named (the y label on a row's first panel)."""
    axis.set_xticks([0, n - 1]); axis.set_xticklabels(['B', 'A'], fontsize=6)
    axis.set_yticks([0, n - 1]); axis.set_yticklabels(['B', 'A'], fontsize=6)
    axis.set_xlabel('E1 quantile bin', fontsize=6, labelpad=1)
    if first:
        axis.set_ylabel('E1 quantile bin', fontsize=6, labelpad=1)


def draw(jobs, params, plt, read):
    import numpy as np
    # a class set's name may say the query's conditions ({reference}, {condition}: the pooled map is of those two)
    asked = next((j.query for j in jobs if getattr(j, 'query', None)), {}) or {}
    words = {'reference': asked.get('reference') or 'the reference', 'condition': asked.get('condition') or
             'the compared condition'}
    named = {k: str(v).format(**words) for k, v in (params['readings'] or {}).items()}
    # A map can have one job per class set. Keep the same maps across rows and only lay out populated rows.
    samples = set(list(dict.fromkeys(j.label for j in jobs))[:max(0, params['max_samples'])])
    readings = list(dict.fromkeys(j.reading for j in jobs if j.label in samples))
    kept = [r for r in named if r in readings] if any(j.reading in named for j in jobs) else readings
    dropped = list(dict.fromkeys(j.reading for j in jobs if j.reading and j.reading not in kept))
    use = [j for j in jobs if j.label in samples and j.reading in kept]
    left_out = len(jobs) - len(use)
    condition = {(job.label, job.reading): job.condition or job.label for job in use}
    names = ordered_conditions(use, params['reference'])
    colours = condition_colours(plt, names)
    strengths = {(job.label, job.reading): number((read(job, 'strength.tsv') or [{}])[0].get('strength_product'))
                 for job in use}
    rows = []                          # (reading, [(panel title, matrix, members)])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for reading in kept:
            mine = [j for j in use if j.reading == reading]
            if params['panels'] == 'map':
                panels = [(j.label, np.log2(np.clip(saddle(j, read), 1e-9, None)), [j]) for j in mine]
            else:
                panels = []
                for name in names:
                    members = [j for j in mine if condition[j.label, j.reading] == name]
                    if members:
                        panels.append((name, np.log2(np.nanmean(np.stack([saddle(j, read) for j in members]), axis=0)),
                                       members))
            if panels:
                rows.append((reading, panels))
    if not rows:
        fig = plt.figure(figsize=(6, 1))
        fig.text(0.5, 0.5, 'No samples to draw at this sample limit.', ha='center', va='center')
        return fig, left_out
    finite = np.concatenate([m[np.isfinite(m)] for _, ps in rows for _, m, _ in ps] or [np.zeros(1)])
    limit = params['color_limit_log2'] or (float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0)
    per_chrom = {}
    if params['by_chromosome'] and kept:
        mains = [j for j in use if j.reading == kept[0] and (j.out / 'by_chrom.tsv').is_file()]
        mains.sort(key=lambda j: (names.index(condition[j.label, j.reading]), j.label))     # by condition, reference first
        for job in mains:
            per_chrom[job.label] = {r['chrom']: number(r.get('strength_product')) for r in read(job, 'by_chrom.tsv')}
    cols = max(1, min(max(len(ps) for _, ps in rows), params['per_row']))
    heights = [3.4 * -(-len(ps) // cols) + 0.4 for _, ps in rows] + ([2.4] if per_chrom else [])
    fig = plt.figure(figsize=(2.7 * cols + 4.4, sum(heights)), layout='constrained')
    # one subfigure a class set, headed by what it answers (the main reading first, in bold); the main one carries the
    # strength of each map beside its saddles; the per-chromosome strength last
    subs = fig.subfigures(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]
    dots = None
    for r, (reading, panels) in enumerate(rows):
        sub = subs[r]
        head = named.get(reading) if reading in named else reading
        if head:
            sub.suptitle(textwrap.fill(head, 46 * cols + 30), fontsize=8, fontweight='bold' if r == 0 else 'normal',
                         x=0.01, ha='left')
        grid = sub.add_gridspec(-(-len(panels) // cols), cols + 1, width_ratios=[1] * cols + [1.5])
        axes, image = [], None
        for k, (title, m, members) in enumerate(panels):
            axis = sub.add_subplot(grid[k // cols, k % cols])
            axes.append(axis)
            image = axis.imshow(m, cmap='RdBu_r', vmin=-limit, vmax=limit, origin='upper')
            frame(axis, m.shape[0], k % cols == 0)
            values = ', '.join(f'{strengths[j.label, j.reading]:.3g}' for j in members
                               if strengths.get((j.label, j.reading)) is not None)
            heading = title + (f' ({len(members)} maps)' if len(members) > 1 else '')
            # A condition with many maps can otherwise print strengths over the adjacent saddle.
            axis.set_title(textwrap.fill(heading, 32)
                           + ('\n' + textwrap.fill(f'AA×BB/AB² {values}', 32) if values else ''), fontsize=7)
        if image is not None:
            sub.colorbar(image, ax=axes, shrink=0.8).set_label('log2 observed / expected', fontsize=6)
        if r == 0:
            dots = sub.add_subplot(grid[:, cols])       # each map's strength in the main reading, a dot a map
    main = kept[0] if kept else None
    for x, name in enumerate(names):
        ys = [strengths[j.label, j.reading] for j in use if j.reading == main and condition[j.label, j.reading] == name
              and strengths.get((j.label, j.reading)) is not None]
        dots.plot([x] * len(ys), ys, 'o', ms=4, color=colours[name])
        if ys:
            dots.plot([x - 0.25, x + 0.25], [sum(ys) / len(ys)] * 2, color=colours[name], lw=1.2)
    dots.set_xticks(range(len(names)))
    dots.set_xticklabels(names, rotation=30, ha='right', fontsize=6)
    dots.set_ylabel('AA×BB/AB² per map' + (f' ({main})' if main else ''), fontsize=7)
    dots.tick_params(labelsize=6)
    for side in ('top', 'right'):
        dots.spines[side].set_visible(False)
    if per_chrom:
        chroms = sorted({c for v in per_chrom.values() for c in v}, key=genome_order)
        axis = subs[-1].add_subplot(111)
        styles = {}
        for label, values in per_chrom.items():
            name = condition[label, main]
            styles[label] = DASHES[sum(1 for x in styles if condition[x, main] == name) % len(DASHES)]
            ys = [values.get(c) if values.get(c) is not None else np.nan for c in chroms]
            axis.plot(range(len(chroms)), ys, marker='o', ms=3, lw=0.8, ls=styles[label], color=colours[name],
                      label=label)
        axis.set_xticks(range(len(chroms)))
        axis.set_xticklabels(chroms, rotation=90, fontsize=6)
        axis.set_ylabel('AA×BB/AB² per chromosome' + (f' ({main})' if main else ''), fontsize=7)
        axis.tick_params(labelsize=6)
        axis.legend(fontsize=6, frameon=False, ncol=min(len(per_chrom), 6))
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    if dropped:
        fig.supxlabel('Also computed, not drawn (their numbers are on the page): ' + ', '.join(dropped), fontsize=6)
    return fig, left_out

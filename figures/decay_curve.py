"""Figure decay_curve: P(s) of each condition (the geometric mean of its maps' curves, their range as a band) on log
axes, the log-log slope the same way, and the log2 ratio of each condition's P(s) to the reference condition's (or, when
the registry pairs maps with their controls, each map's to its paired control's, a band over the pairs of a
condition). lines=sample draws each map's own curve instead (one colour a condition, a dash a map)."""
import math
import warnings

from _figure import DASHES, condition_colours, number


def curve(job, read, table, column):
    """(log10 distances, values) of a job's table, rows with a value only."""
    rows = [(number(r.get('distance_bp')), number(r.get(column))) for r in read(job, table)]
    return [(math.log10(d), v) for d, v in rows if d and d > 0 and v is not None]


def on_grid(points, grid, log_values):
    import numpy as np
    if len(points) < 2:
        return np.full(len(grid), np.nan)
    xs = np.array([x for x, _ in points])
    ys = np.array([(math.log10(v) if v > 0 else np.nan) if log_values else v for _, v in points])
    return np.interp(grid, xs, ys, left=np.nan, right=np.nan)


def draw(jobs, params, plt, read, design=None):
    import numpy as np
    shown = jobs[:params['max_series']]
    conditions = list(dict.fromkeys(job.condition or job.label for job in shown))
    reference = params['reference'] or conditions[0]
    colour = condition_colours(plt, conditions)
    curves = {job.label: curve(job, read, 'curve.tsv', 'ps') for job in shown}
    slopes = {job.label: curve(job, read, 'derivative.tsv', 'slope') for job in shown}
    xs = sorted({x for c in curves.values() for x, _ in c})
    grid = np.array(xs) if xs else np.zeros(0)
    logp = {label: on_grid(c, grid, True) for label, c in curves.items()}
    slope = {label: on_grid(c, grid, False) for label, c in slopes.items()}
    of = {job.label: job.condition or job.label for job in shown}
    pairs = {s: f.get('paired_control') for s, f in (design or {}).items() if f.get('paired_control') in of and s in of}
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 3.8), layout='constrained')
    distance = 10 ** grid

    def band(axis, values, name, log_values):
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            stack = np.array(values)
            mean, lo, hi = np.nanmean(stack, axis=0), np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)
        f = (lambda v: 10 ** v) if log_values else (lambda v: v)
        n = len(values)
        axis.plot(distance, f(mean), color=colour[name], lw=1.4, label=f'{name} ({n} map{"s" if n > 1 else ""})')
        if n > 1:
            axis.fill_between(distance, f(lo), f(hi), color=colour[name], alpha=0.2, lw=0)

    for name in conditions:
        members = [job.label for job in shown if of[job.label] == name]
        if params['lines'] == 'sample':
            for k, label in enumerate(members):
                style = DASHES[k % len(DASHES)]
                left.plot(distance, 10 ** logp[label], color=colour[name], ls=style, lw=1.0, label=label)
                middle.plot(distance, slope[label], color=colour[name], ls=style, lw=1.0)
        else:
            band(left, [logp[m] for m in members], name, True)
            band(middle, [slope[m] for m in members], name, False)
    if params['mark_slope_maximum']:
        for job in shown:
            for row in read(job, 'summary.tsv')[:1] if (job.out / 'summary.tsv').is_file() else []:
                value = number(row.get('deriv_max_below_1mb_bp'))
                if value:
                    middle.axvline(value, color=colour[of[job.label]], lw=0.6, ls=':')
    # the ratio: each map over its paired control where the registry pairs them, else each condition's mean over the
    # reference condition's mean
    what = 'each map over its paired control' if pairs else f'each condition over {reference} (the mean of its maps)'
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.nanmean(np.array([logp[j.label] for j in shown if of[j.label] == reference]), axis=0)
        for name in conditions:
            if pairs:
                values = [(logp[s] - logp[c]) * math.log2(10) for s, c in pairs.items() if of[s] == name]
            elif name != reference:
                values = [(logp[j.label] - ref) * math.log2(10) for j in shown if of[j.label] == name]
            else:
                values = []
            if values:
                stack = np.array(values)
                right.plot(distance, np.nanmean(stack, axis=0), color=colour[name], lw=1.4, label=name)
                if len(values) > 1:
                    right.fill_between(distance, np.nanmin(stack, axis=0), np.nanmax(stack, axis=0),
                                       color=colour[name], alpha=0.2, lw=0)
    right.axhline(0, color='0.5', lw=0.6)
    if right.get_legend_handles_labels()[1]:
        right.set_title(what, fontsize=7, loc='left')
        right.legend(fontsize=7, frameon=False)
    left.set(xscale='log', yscale='log', xlabel='distance (bp)', ylabel='contact probability P(s)')
    middle.set(xscale='log', xlabel='distance (bp)', ylabel='d log P / d log s')
    right.set(xscale='log', xlabel='distance (bp)', ylabel='log2 P(s) ratio')
    for axis in (left, middle, right):
        axis.grid(alpha=0.25, lw=0.5)
    left.legend(fontsize=7, frameon=False)
    return fig, len(jobs) - len(shown)

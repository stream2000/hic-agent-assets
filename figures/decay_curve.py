"""Figure decay_curve: P(s) of each condition (the geometric mean of its maps' curves, their range as a band) on log
axes, the log-log slope the same way, and the log2 ratio of each condition's P(s) to the reference condition's (or, when
the registry pairs maps with their controls, each map's to its paired control's, a band over the pairs of a
condition). lines=sample draws each map's own curve instead (one colour a condition, a dash a map)."""
import math
import warnings

from _figure import DASHES, condition_colours, number, ratio_reference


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


def ratio_curves(jobs, given, design, logp, of):
    """Log2 ratios on the common distance grid, preserving the registered pairing when available."""
    import numpy as np
    reference, source = ratio_reference(jobs, list(dict.fromkeys(of.values())), given)
    paired = {s: f['paired_control'] for s, f in (design or {}).items() if s in of and f.get('paired_control')}
    ratios = {}
    if paired:
        missing = 0
        for sample, control in paired.items():
            if control not in of:
                missing += 1
                continue
            if source != 'first condition' and of[control] != reference:
                raise ValueError(f'paired control {control} belongs to {of[control]}, incompatible with reference {reference}')
            ratios.setdefault(of[sample], []).append((logp[sample] - logp[control]) * math.log2(10))
        note = 'each map over its paired control'
        if missing:
            note += f' ({missing} missing control{"s" if missing != 1 else ""})'
        return ratios, note
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        denominator = np.nanmean([logp[s] for s in of if of[s] == reference], axis=0)
    for sample, condition in of.items():
        if condition != reference:
            ratios.setdefault(condition, []).append((logp[sample] - denominator) * math.log2(10))
    return ratios, f'each condition over {reference} ({source}, geometric mean)' if ratios else ''


def draw(jobs, params, plt, read, design=None):
    import numpy as np
    shown = jobs[:params['max_series']]
    conditions = list(dict.fromkeys(job.condition or job.label for job in shown))
    colour = condition_colours(plt, conditions)
    curves = {job.label: curve(job, read, 'curve.tsv', 'ps') for job in shown}
    slopes = {job.label: curve(job, read, 'derivative.tsv', 'slope') for job in shown}
    xs = sorted({x for c in curves.values() for x, _ in c})
    grid = np.array(xs) if xs else np.zeros(0)
    logp = {label: on_grid(c, grid, True) for label, c in curves.items()}
    slope = {label: on_grid(c, grid, False) for label, c in slopes.items()}
    of = {job.label: job.condition or job.label for job in shown}
    ratios, what = ratio_curves(jobs, params['reference'], design, logp, of)
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 3.8), layout='constrained')
    distance = 10 ** grid

    def band(axis, values, name, log_values):
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            stack = np.array(values)
            mean, lo, hi = np.nanmean(stack, axis=0), np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)
        f = (lambda v: 10 ** v) if log_values else (lambda v: v)
        n = len(values)
        label = name if axis is right else f'{name} ({n} map{"s" if n > 1 else ""})'
        axis.plot(distance, f(mean), color=colour[name], lw=1.4, label=label)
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
    for name, values in ratios.items():
        band(right, values, name, False)
    right.axhline(0, color='0.5', lw=0.6)
    if what:
        right.set_title(what, fontsize=7, loc='left')
    if ratios:
        right.legend(fontsize=7, frameon=False)
    style = 'per map' if params['lines'] == 'sample' else 'geometric mean and range'
    left.set_title(f'P(s) {style} · interpolated on log-log axes', fontsize=7, loc='left')
    middle.set_title('Slope from derivative.tsv · interpolated in log distance', fontsize=7, loc='left')
    left.set(xscale='log', yscale='log', xlabel='distance (bp)', ylabel='contact probability P(s)')
    middle.set(xscale='log', xlabel='distance (bp)', ylabel='d log P / d log s')
    right.set(xscale='log', xlabel='distance (bp)', ylabel='log2 P(s) ratio')
    for axis in (left, middle, right):
        axis.grid(alpha=0.25, lw=0.5)
    left.legend(fontsize=7, frameon=False)
    return fig, len(jobs) - len(shown)

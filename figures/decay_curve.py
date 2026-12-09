"""Figure decay_curve: P(s) of every sample on log axes, and the log-log slope beside it."""
import math


def draw(jobs, params, plt, read):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    shown = jobs[:params['max_series']]
    for job in shown:
        curve = read(job, 'curve.tsv')
        left.plot([float(r['distance_bp']) for r in curve if r.get('ps') not in ('', None)],
                  [float(r['ps']) for r in curve if r.get('ps') not in ('', None)], lw=1.2, label=job.label)
        slope = read(job, 'derivative.tsv')
        line, = right.plot([float(r['distance_bp']) for r in slope if r['slope'] not in ('', 'nan')],
                           [float(r['slope']) for r in slope if r['slope'] not in ('', 'nan')], lw=1.2)
        if params['mark_slope_maximum']:
            for row in read(job, 'summary.tsv')[:1]:
                value = row.get('deriv_max_below_1mb_bp')
                if value not in (None, '', 'nan') and math.isfinite(float(value)):
                    right.axvline(float(value), color=line.get_color(), lw=0.8, ls=':')
    left.set(xscale='log', yscale='log', xlabel='distance (bp)', ylabel='contact probability P(s)')
    right.set(xscale='log', xlabel='distance (bp)', ylabel='d log P / d log s')
    for axis in (left, right):
        axis.grid(alpha=0.25, lw=0.5)
    left.legend(fontsize=7, frameon=False)
    return fig, len(jobs) - len(shown)

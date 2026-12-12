"""Contact map ratios to the reference from contact_map_ratio."""
from _mapplot import map_figure


def draw(jobs, params, plt, read):
    return map_figure(jobs[0], params, plt, read, 'ratio')

"""Contact maps on a shared colour scale from contact_map."""
from _mapplot import map_figure


def draw(jobs, params, plt, read):
    return map_figure(jobs[0], params, plt, read, jobs[0].params['values'])

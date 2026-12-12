"""Pearson correlation of contact profiles from contact_correlation_map."""
from _mapplot import map_figure


def draw(jobs, params, plt, read):
    return map_figure(jobs[0], params, plt, read, 'pearson')

"""What the figures share (hicrun.figures puts this folder and recipes/ on the path while a figure loads): a number
from a table cell, a colour a condition, a dash a map within it."""
import math
import warnings

DASHES = ('-', '--', ':', '-.')


def number(value):
    """A finite float from a table cell, or None."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def condition_colours(plt, conditions):
    """{condition: colour}, one of tab10 a condition in their order."""
    return {c: plt.get_cmap('tab10')(k % 10) for k, c in enumerate(dict.fromkeys(conditions))}


def ratio_reference(jobs, conditions, given):
    """Return the denominator and its origin. Never silently replace a requested condition."""
    if given is not None:
        reference, source = given, 'specified'
    else:
        asked = {j.query['reference'] for j in jobs if j.query.get('reference')}
        if len(asked) > 1:
            raise ValueError('different query references, give reference= to choose one')
        reference, source = (asked.pop(), 'query') if asked else (conditions[0], 'first condition')
    if reference not in conditions:
        raise ValueError(f'reference {reference!r} is not among the conditions shown: {", ".join(conditions)}')
    return reference, source


def pileup_panels(jobs, params, groups, matrix):
    """Summarise pileup.tsv for display. Each map has equal weight in the mean before the log."""
    import numpy as np
    names = list(groups)
    reference, source = ratio_reference(jobs, names, params['reference'])
    shown = ([reference] + [n for n in names if n != reference])[:params['max_conditions']]
    with np.errstate(all='ignore'), warnings.catch_warnings():  # masked cells can be missing in every map
        warnings.simplefilter('ignore', RuntimeWarning)
        means = {n: np.log2(np.nanmean(np.stack([matrix(j) for j in groups[n]]), axis=0)) for n in shown}
    ratios = {n: means[n] - means[reference] for n in shown[1:]}
    note = 'log2 of the mean O/E across maps'
    if ratios:
        note += f' · reference {reference} ({source})'
    return shown, means, ratios, note


def condition_axes(plt, conditions, ratios, width=2.7, height=3.2):
    """(fig, condition axes, ratio axes) of a figure with a panel per condition and a ratio panel per condition after
    the reference: one row while five panels fit it, else the ratios in a second row, each under its condition."""
    panels = conditions + ratios
    if panels <= 5:
        fig, axes = plt.subplots(1, panels, figsize=(width * panels + 1.0, height), squeeze=False, layout='constrained')
        axes = list(axes[0])
        return fig, axes[:conditions], axes[conditions:]
    fig, axes = plt.subplots(2, conditions, figsize=(width * conditions + 1.0, 2 * height), squeeze=False,
                             layout='constrained')
    axes[1][0].axis('off')                  # the reference has no ratio to itself
    return fig, list(axes[0]), list(axes[1][1:1 + ratios])


def wrapped_axes(plt, n, per_row, width, height):
    """(fig, axes) of n panels in rows of at most per_row; the cells left over are turned off."""
    cols = max(1, min(n, per_row))
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols + 0.8, height * rows), squeeze=False)
    flat = [a for row in axes for a in row]
    for axis in flat[n:]:
        axis.axis('off')
    return fig, flat[:n]

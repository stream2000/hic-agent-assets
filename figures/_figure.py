"""What the figures share (hicrun.figures puts this folder and recipes/ on the path while a figure loads): a number
from a table cell, a colour a condition, a dash a map within it."""
import math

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

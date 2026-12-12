"""Replace unavailable target bin sizes by the closest shared sizes in log space."""
import math

description = 'nearest shared layer(s)'


def select(targets, eligible):
    """Break ties toward the finer resolution and run each selected layer once."""
    return sorted({min(eligible, key=lambda r, t=int(v): (abs(math.log(r / t)), r)) for v in targets})

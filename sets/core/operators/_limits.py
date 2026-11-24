"""Limits of the data that are not errors."""


class DataUnavailable(Exception):
    """This step cannot give a result for these inputs because of the data (e.g. a same-depth draw too shallow to
    balance), not because of a fault. The engine marks the steps that need this result unavailable, with this reason,
    and runs the rest; it reads the marker attribute, so an asset set needs no engine import."""
    data_unavailable = True


class InputFileError(ValueError):
    """A file this step was given cannot be read (damaged, not the format it claims, a member missing). The engine reads the
    marker attribute, as it reads data_unavailable, and tells the caller the routes it has; the message states the facts
    (which file, where, what is wrong) and does not ask for another file."""
    input_file = True


def nothing_to_draw(title, what):
    """The plot of an empty table: unavailable with the reason, not a figure with no panel (or a division by zero)."""
    return DataUnavailable(f'{title}: nothing to draw ({what}; the table it plots has no rows, so there is no figure)')

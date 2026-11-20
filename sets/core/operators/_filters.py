"""Row filters of the table verbs (plot_table, plot_pairs, sample_pair_difference, pair_contrast): `filter`
{column: value or list of values}. Kept out of _common.py, which every operator's version hashes."""
import numpy as np
import pandas as pd


def same_value(column, wanted):
    """Rows of a table column equal to one of the wanted values (a value or a list): the same text, or the same
    number however written (a filter written 200000 keeps the rows a table stores as 200000.0; node 1, 11-15).
    Booleans and text match as text only."""
    wanted = list(np.atleast_1d(np.asarray(wanted, dtype=object)))
    keep = column.astype(str).isin([str(w) for w in wanted])
    numbers = [float(w) for w in wanted if not isinstance(w, (bool, np.bool_)) and _number(w)]
    if numbers and not pd.api.types.is_bool_dtype(column):
        keep |= pd.to_numeric(column, errors="coerce").isin(numbers)
    return keep


def _number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False

"""Read class labels from typed operator outputs and imported interval sets."""
import pandas as pd

from ._common import read_table
from ._columns import column_of


def class_intervals(intervals, column):
    """Read labels from an operator output or an imported interval set."""
    frame = read_table(intervals.path)[0]
    if column not in frame:
        side = intervals.path.with_name('annotations.parquet')
        annotations = read_table(side)[0] if side.exists() else pd.DataFrame()
        source = ((intervals.facts.get('derivation') or {}).get('options') or {}).get('columns', {})
        name = str(source.get(column, column))
        if name in annotations:
            frame = frame.assign(**{column: annotations[name].to_numpy()})
        else:
            held = column_of(frame.columns, column)         # a 1-based position of the interval table
            if held not in frame:
                raise ValueError(f"interval class column {column!r} is missing from {intervals.object_id}")
            column = held
    return frame.assign(chrom=frame.chrom.astype(str), interval_class=frame[column].astype('string'))

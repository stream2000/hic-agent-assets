"""The column a selector parameter names: a header, or a 1-based position. Imports nothing, so a script run in an image reads it too."""
from numbers import Integral


def column_of(columns, selector):
    """The label of the column that `selector` names in `columns`. A selector is a header name or a 1-based position (an int or a
    string of digits). A header that equals the selector as written is the name, so a column headed `2` is found by its name and a
    column with a blank header by its position. A selector that is neither a header nor a position is returned as it is, for the
    caller's own message; a position beyond the table is refused."""
    labels = list(columns)
    if isinstance(selector, bool) or selector in labels:
        return selector
    if isinstance(selector, Integral) or (isinstance(selector, str) and selector.strip().isdigit()):
        position = int(str(selector).strip())
        if not 1 <= position <= len(labels):
            raise ValueError(f"column position {position} is outside the table, which has {len(labels)} columns "
                             "(positions count from 1)")
        return labels[position - 1]
    return selector

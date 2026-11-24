"""Within-track A/B transitions between touching finite bins; zero belongs to A."""
import numpy as np

from ._common import COORDS, one, output, read_table, sorted_table, write_table
from ._columns import column_of


def transitions(track, value_column="E1"):
    ordered = sorted_table(track)
    value_column = column_of(track.columns, value_column)
    previous = ordered.shift()
    values = ordered[value_column]
    left = previous[value_column]
    changed = (ordered.chrom.eq(previous.chrom) & ordered.start.eq(previous.end)
               & np.isfinite(values) & np.isfinite(left) & values.ge(0).ne(left.ge(0)))
    result = ordered.loc[changed, COORDS].copy()
    result["transition_position"] = result.start
    result["left_start"] = previous.loc[changed, "start"].astype("int64")
    result["left_end"] = previous.loc[changed, "end"].astype("int64")
    result["left_label"] = np.where(left[changed].ge(0), "A", "B")
    result["right_label"] = np.where(values[changed].ge(0), "A", "B")
    return result.reset_index(drop=True)


def run(ctx, inputs, params):
    track = one(inputs, "track")
    table = read_table(track.path)[0]
    frame = transitions(table, params["value_column"])
    facts = {**track.facts, "reference_track": track.object_id,
             "derivation": {"method": "within-track PC1 sign changes", "external": False},
             "value_column": column_of(table.columns, params["value_column"]), "zero_label": "A",
             "interval_definition": "right PC1 bin at touching finite opposite-label bins",
             "transition_position": "start of right bin", "gap_policy": "do not bridge non-finite or missing bins",
             "coordinate_system": "0-based half-open"}
    return output("transitions", write_table(ctx, "transitions.parquet", frame, facts, tsv=True),
                  facts=facts, stats={"n_transitions": len(frame)})

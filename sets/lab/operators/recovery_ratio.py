"""Endpoint-normalized recovery on caller-aligned metric or feature rows."""
import numpy as np
import pandas as pd

from ._common import one, output, read_table, write_table


def recovery(frame, *, condition_column, value_column, id_columns, reference_condition,
             depleted_condition, recovery_conditions):
    selected = frame.loc[frame[condition_column].isin(
        [reference_condition, depleted_condition, *recovery_conditions])].copy()
    keys = id_columns or ["_recovery_unit"]
    if not id_columns:
        selected["_recovery_unit"] = 0
    wide = selected.pivot(index=keys, columns=condition_column, values=value_column)
    wide = wide.reindex(columns=list(dict.fromkeys(
        [reference_condition, depleted_condition, *recovery_conditions])))
    rows = []
    for condition in recovery_conditions:
        result = wide.index.to_frame(index=False) if id_columns else pd.DataFrame(index=range(len(wide)))
        upper = wide[reference_condition].to_numpy(dtype=float)
        lower = wide[depleted_condition].to_numpy(dtype=float)
        current = wide[condition].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            denominator = upper - lower
            ratio = (current - lower) / denominator
        valid = (np.isfinite(upper) & np.isfinite(lower) & np.isfinite(current)
                 & np.isfinite(denominator) & (denominator != 0) & np.isfinite(ratio))
        result["condition"] = condition
        result["reference_value"], result["depleted_value"], result["recovery_value"] = upper, lower, current
        result["denominator"] = denominator
        result["recovery_ratio"] = np.where(valid, ratio, np.nan)
        result["status"] = np.where(valid, "evaluable", "not_evaluable")
        result["reason"] = np.where(valid, "", np.where(denominator == 0, "zero denominator",
                                                       "non-finite or missing value/denominator/result"))
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def run(ctx, inputs, params):
    scores = one(inputs, "scores")
    frame = recovery(read_table(scores.path)[0], **params)
    facts = {**scores.facts, "source_scores": scores.object_id,
             "reference_condition": params["reference_condition"],
             "depleted_condition": params["depleted_condition"],
             "recovery_conditions": params["recovery_conditions"],
             "condition_column": params["condition_column"], "value_column": params["value_column"],
             "id_columns": params["id_columns"],
             "normalization_level": "per_feature" if params["id_columns"] else "aggregate",
             "formula": "(recovery - depleted) / (reference - depleted)",
             "clip": False, "undefined": "not_evaluable"}
    return output("ratios", write_table(ctx, "recovery.parquet", frame, facts, tsv=True),
                  facts=facts, stats={"n_rows": len(frame),
                                     "n_undefined": int(frame.status.eq("not_evaluable").sum())})

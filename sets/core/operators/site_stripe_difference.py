"""Pointwise O/E stripe differences against a reference condition."""
import pandas as pd

from ._common import outputs, read_table, write_table

def run(ctx, inputs, params):
    reference = params["reference_condition"]
    profiles = pd.concat([read_table(obj.path)[0] for obj in inputs["profiles"]], ignore_index=True)
    profiles = profiles.drop(columns=[c for c in ("reach_bp", "reach_flag") if c in profiles])   # a per-direction reading, not a pointwise value
    key = ["direction", "distance_bp"]
    controls = profiles.loc[profiles.condition.eq(reference)]
    if controls.empty:
        raise ValueError(f"no stripe profiles in reference condition {reference!r}")
    baseline = (controls.groupby(key, as_index=False).value.agg(reference_value="mean", n_reference="count"))
    difference = profiles.loc[profiles.condition.ne(reference)].merge(baseline, on=key, validate="many_to_one")
    difference = difference.assign(reference_condition=reference,
                                   difference=difference.value - difference.reference_value)
    return outputs({"difference": write_table(ctx, "result/site_stripe_profile/difference.parquet", difference, tsv=True)})

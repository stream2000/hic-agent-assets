"""Decide boundaries from a threshold-free insulation track: the only thresholded step.

Rule (same as cooltools 0.7.0 insulation): strength >= cutoff, where the cutoff is
threshold_li over the track's boundary_strength column (Li), threshold_otsu over its
finite values (Otsu), or the given number. With a `cutoff` input (boundary_cutoff: one value for every
sample of a comparison) that value is used instead and the rule is not applied to this track. Every call also gets `evaluable`; with
support_fraction given it means finite score, centre not a bad bin, n_valid_pixels >=
support_fraction*((window//bin)^2-1) and the window inside the chromosome (otherwise True)."""
import numpy as np
import pandas as pd
from skimage.filters import threshold_li, threshold_otsu

from ._common import (COORDS, one, output, read_table, select_window,
                                      sorted_table, write_table, evaluable_bins)


def cutoff(strength, threshold):
    if threshold == "Li":
        return float(threshold_li(strength))
    if threshold == "Otsu":
        finite = strength[np.isfinite(strength)]
        return float(threshold_otsu(finite)) if len(finite) else np.inf
    return float(threshold)


def run(ctx, inputs, params):
    obj = one(inputs, "track")
    frame, meta = read_table(obj.path)
    window = select_window(obj, params, frame)
    threshold = params.get("threshold", "Li")
    strength = frame[f"boundary_strength_{window}"].to_numpy(float)
    shared = inputs.get("cutoff") or []
    value = float(shared[0].facts["cutoff"]) if shared else cutoff(strength, threshold)
    support_fraction = params.get("support_fraction")
    frame["evaluable"] = (True if support_fraction is None else
                          evaluable_bins(ctx, obj, frame, window, support_fraction))
    called = frame.loc[strength >= value, COORDS + [f"boundary_strength_{window}", "evaluable"]]
    called = sorted_table(called.rename(columns={f"boundary_strength_{window}": "strength"}))
    called_on = [{"sample": obj.facts.get("sample"), "condition": obj.facts.get("condition"),
                  "matrix": obj.facts.get("matrix"),
                  "members": meta.get("members") or [obj.facts.get("sample")]}]
    # what the boundary set is, as a card names it beside a registered set (registered_boundary_set.DETECTOR)
    detector = (f"cooltools 0.7.0 insulation, {threshold if not shared else 'shared'} threshold, called here"
                + (f", evaluable at support_fraction {support_fraction}" if support_fraction is not None else ""))
    facts = {"called_on": called_on, "sample": obj.facts.get("sample"),
             "condition": obj.facts.get("condition"), "derivation": {
                 "method": "cooltools.insulation", "detector": detector, "window": window, "threshold": threshold,
                 "cutoff": value, "support_fraction": support_fraction,
                 "steps": [], "external": False,
                 **({"threshold_source": shared[0].facts["source"]} if shared else {})}}
    path = write_table(ctx, "boundaries.parquet", called, facts)
    # Delivered: the threshold actually used for this sample and window (one row; the engine merges
    # the samples' rows into one table).
    where = f"result/call_boundaries/w{window}/{obj.facts.get('sample')}/"
    (ctx.staging / where).mkdir(parents=True)
    write_table(ctx, where + "thresholds.parquet", pd.DataFrame([dict(
        window_bp=int(window), sample=obj.facts.get("sample"), condition=obj.facts.get("condition"),
        threshold_rule=str(threshold), cutoff=value, n_scored_bins=int(np.isfinite(strength).sum()),
        n_boundaries=len(called), n_evaluable=int(called.evaluable.sum()))]), facts, tsv=True)
    called[COORDS].to_csv(ctx.staging / "boundaries.bed", sep="\t", index=False, header=False)
    return output("boundaries", path, facts=facts,
                  stats={"n_boundaries": len(called), "n_evaluable": int(called.evaluable.sum()),
                         "cutoff": value,
                         # The rule and the cutoff it gave for this sample reach the delivered parameters table.
                         "settings": {"threshold_rule": threshold, "cutoff": value,
                                      **({"threshold_source": shared[0].facts["source"]} if shared else {})},
                         # window=null takes the track's only insulation window.
                         **({"effective_params": {"window": window}} if params.get("window") != window else {})})

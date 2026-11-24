"""Decide boundaries from a threshold-free insulation track: the only thresholded step.

Rule (same as cooltools 0.7.0 insulation): strength >= cutoff, where the cutoff is
threshold_li over the track's boundary_strength column (Li), threshold_otsu over its
finite values (Otsu), or the given number. `crane_delta` is the other published rule, Crane et al. 2015 (Methods, "TAD
Calling (Insulation Square Analysis)"): the delta vector of the insulation score (the mean over the crane_flank_bp left
of a bin minus the mean over the crane_flank_bp right of it), boundaries at its positive-to-negative zero crossings,
each with a strength (the delta at the local maximum to the left minus the delta at the local minimum to the right),
and strengths below crane_min_strength removed. With a `cutoff` input (boundary_cutoff: one value for every
sample of a comparison) that value is used instead and the rule is not applied to this track. Every call also gets `evaluable`; with
support_fraction given it means finite score, centre not a bad bin, n_valid_pixels >=
support_fraction * the track's largest n_valid_pixels (cooltools find_boundaries' min_frac_valid_pixels rule) and the
window inside the chromosome (otherwise True)."""
import numpy as np
import pandas as pd
from skimage.filters import threshold_li, threshold_otsu

from ._limits import DataUnavailable
from ._common import (COORDS, one, output, read_table, select_window,
                                      sorted_table, write_table, evaluable_bins)


def cutoff(strength, threshold):
    if threshold == "Li":
        return float(threshold_li(strength))
    if threshold == "Otsu":
        finite = strength[np.isfinite(strength)]
        return float(threshold_otsu(finite)) if len(finite) else np.inf
    return float(threshold)


CRANE = "crane_delta"


ZERO_DELTA = 1e-12     # a delta this close to zero is the rounding of a sum of scores, not a difference of the two flanks


def crane_boundaries(frame, window, flank_bp, min_strength):
    """Crane et al. 2015 boundaries on one track: (rows of the called bins as a frame with `strength`, the number of bins
    that have a finite delta). The delta of a bin is the mean log2 insulation score over the `flank_bp` to its left
    (the bins before it) minus the mean over the `flank_bp` to its right (the bins after it); a bin whose two flanks are
    not whole and finite (a chromosome end, a bad bin) has no delta, and a sign change is never read across such a bin.
    A boundary is a bin where delta goes from positive to zero or below; of the two bins either side of the crossing it
    is the one whose delta is nearer zero. Its strength is the largest delta of the positive stretch ending at the
    crossing minus the smallest delta of the non-positive stretch starting after it (Crane's left maximum and right
    minimum). A boundary with a strength below `min_strength` is removed."""
    score = frame[f"log2_insulation_score_{window}"].to_numpy(float)
    size = int(np.median((frame.end - frame.start).to_numpy())) if len(frame) else 0
    n = max(1, int(round(flank_bp / size))) if size else 1
    keep = []
    strengths = []
    finite_bins = 0
    for rows in frame.groupby("chrom", sort=False, observed=True).indices.values():
        rows = np.asarray(rows)[np.argsort(frame.start.to_numpy()[rows], kind="stable")]
        s = score[rows]
        m = len(s)
        delta = np.full(m, np.nan)
        for i in range(n, m - n):
            left, right = s[i - n:i], s[i + 1:i + 1 + n]
            if np.isfinite(left).all() and np.isfinite(right).all():
                delta[i] = left.mean() - right.mean()
        delta[np.abs(delta) < ZERO_DELTA] = 0.0      # float noise: the centre of a symmetric valley is a zero on every platform
        finite_bins += int(np.isfinite(delta).sum())
        for i in range(m - 1):
            a, b = delta[i], delta[i + 1]
            if not (np.isfinite(a) and np.isfinite(b) and a > 0 >= b):
                continue
            j = i
            while j > 0 and np.isfinite(delta[j - 1]) and delta[j - 1] > 0:
                j -= 1
            k = i + 1
            while k + 1 < m and np.isfinite(delta[k + 1]) and delta[k + 1] <= 0:
                k += 1
            strength = float(delta[j:i + 1].max() - delta[i + 1:k + 1].min())
            if strength >= min_strength:
                keep.append(rows[i + 1] if abs(b) <= abs(a) else rows[i])
                strengths.append(strength)
    called = frame.iloc[keep].copy() if keep else frame.iloc[:0].copy()
    called["crane_strength"] = strengths
    return called, finite_bins


def require_finite_strength(obj, frame, window, strength):
    """A track with no finite boundary strength has nothing to call from: Li and Otsu give no cutoff (NaN, inf) and
    any rule calls no boundary, which would read as "every boundary lost". A limit of the data (DataUnavailable: the
    steps that need it are unavailable with this reason, the rest runs), saying what the track holds."""
    if np.isfinite(strength).any():
        return
    sample, n = obj.facts.get("sample"), len(frame)
    bad = int(frame["is_bad_bin"].sum()) if "is_bad_bin" in frame else None
    score = f"log2_insulation_score_{window}"
    scored = int(np.isfinite(frame[score].to_numpy(float)).sum()) if score in frame else None
    size = int((frame.end - frame.start).median()) if n else 0
    span = f" ({window // size} bins of {size} bp)" if size else ""
    why = ("every bin is a bad bin: the matrix's weight column has no finite value at this bin size (a balance stored "
           "as NaN); use another bin size or leave the sample out (exclude_samples)" if n and bad == n else
           f"no bin has a finite insulation score with this window{span}; give a larger window or a smaller bin size"
           if scored == 0 else "the insulation score has no peak with a finite prominence")
    raise DataUnavailable(f"the insulation track of sample {sample} at window {window} bp has no finite boundary strength on "
                     f"any of its {n} bins" + (f" ({bad} bad bins, {scored} with a finite insulation score)"
                                               if bad is not None and scored is not None else "")
                     + f", so no cutoff can be set and no boundary called: {why}")


def run(ctx, inputs, params):
    obj = one(inputs, "track")
    frame, meta = read_table(obj.path)
    window = select_window(obj, params, frame)
    threshold = params.get("threshold", "Li")
    strength = frame[f"boundary_strength_{window}"].to_numpy(float)
    shared = inputs.get("cutoff") or []
    crane = threshold == CRANE
    if crane and shared:
        raise ValueError("threshold crane_delta sets its own strength limit on each sample's track, so a shared cutoff "
                         "(boundary_cutoff) does not apply to it; leave the shared cutoff out or use Li, Otsu or a number")
    require_finite_strength(obj, frame, window, frame[f"log2_insulation_score_{window}"].to_numpy(float) if crane else strength)
    if crane:
        value = float(params.get("crane_min_strength", 0.1))
    else:
        value = float(shared[0].facts["cutoff"]) if shared else cutoff(strength, threshold)
    support_fraction = params.get("support_fraction")
    frame["evaluable"] = (True if support_fraction is None else
                          evaluable_bins(ctx, obj, frame, window, support_fraction))
    if crane:
        called, n_scored = crane_boundaries(frame, window, float(params.get("crane_flank_bp", 100000)), value)
        called = sorted_table(called.rename(columns={"crane_strength": "strength"})[COORDS + ["strength", "evaluable"]])
    else:
        n_scored = int(np.isfinite(strength).sum())
        called = frame.loc[strength >= value, COORDS + [f"boundary_strength_{window}", "evaluable"]]
        called = sorted_table(called.rename(columns={f"boundary_strength_{window}": "strength"}))
    called_on = [{"sample": obj.facts.get("sample"), "condition": obj.facts.get("condition"),
                  "matrix": obj.facts.get("matrix"),
                  "members": meta.get("members") or [obj.facts.get("sample")]}]
    # what the boundary set is, as a card names it beside a registered set (registered_boundary_set.DETECTOR)
    detector = (f"cooltools 0.7.0 insulation, {threshold if not shared else 'shared'} threshold, called here"
                if not crane else
                f"cooltools 0.7.0 insulation track, Crane 2015 delta rule ({int(params.get('crane_flank_bp', 100000))} bp each side, "
                f"strength >= {value:g}), called here")
    detector += f", evaluable at support_fraction {support_fraction}" if support_fraction is not None else ""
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
        threshold_rule=str(threshold), cutoff=value, n_scored_bins=n_scored,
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

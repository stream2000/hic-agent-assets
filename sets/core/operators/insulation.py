"""cooltools insulation on whole chromosomes, with explicit named weights.

Threshold-free by default: the track keeps scores, valid-pixel support and boundary
strength; deciding which bins are boundaries is call_boundaries' job, so changing the
threshold reuses every insulation track. A given threshold adds is_boundary_<w> columns. `window` is one window or a list:
cooltools computes all of them in one pass, one set of columns per window, and the actions reading the track take
their own window's."""
import cooler
import cooltools
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from threadpoolctl import threadpool_limits

from ._common import balance_scope, chrom_view, one, outputs, sorted_table, write_table


def run(ctx, inputs, params):
    obj = one(inputs, "matrix")
    clr = cooler.Cooler(obj.uri)
    window = params["window"]
    windows = sorted({int(w) for w in window}) if isinstance(window, list) else [int(window)]
    if not windows:
        raise ValueError("insulation needs at least one window")
    threshold = params.get("threshold")
    view = chrom_view(clr)
    if params.get("chroms"):
        view = view.loc[view.chrom.isin(params["chroms"])].reset_index(drop=True)
    with threadpool_limits(limits=1):
        frame = cooltools.insulation(
            clr, windows, view_df=view,
            # cooltools 0.7 passes NaN strengths to skimage Otsu, which raises.
            # Calculate its unchanged scores/strengths first; apply Otsu to
            # finite strengths below, rather than replacing missing bins by 0.
            threshold=0.0 if threshold in ("Otsu", None) else threshold,
            clr_weight_name=params.get("weight", "weight"), nproc=ctx.nproc,
            **({"ignore_diags": params["ignore_diags"]} if "ignore_diags" in params else {}))
    if threshold == "Otsu":
        for win in windows:
            strength = frame[f"boundary_strength_{win}"]
            valid = np.isfinite(strength)
            if valid.any():
                frame[f"is_boundary_{win}"] = valid & (strength >= threshold_otsu(strength[valid].to_numpy()))
            else:
                frame[f"is_boundary_{win}"] = False
    if threshold is None:
        frame = frame.drop(columns=[c for c in frame if c.startswith("is_boundary_")])
    facts = {"method": "cooltools.insulation", "window": windows if isinstance(window, list) else windows[0]}
    if "sampling" in obj.facts:  # a thinned matrix: its seed pairs the track with the same draw's other tracks
        facts["depth_seed"] = obj.facts["sampling"]["seed"]
    meta = dict(facts, threshold=threshold, matrix=obj.object_id, members=obj.facts.get("members"))
    settings = {"cooltools.insulation threshold": 0.0} if threshold in ("Otsu", None) else {}
    settings["balance_scope"] = balance_scope(clr, obj, params.get("weight", "weight"))
    # the matrix id is the record's (call_boundaries names it in called_on); the file leaves it out (content_facts)
    variance_rows = []
    for win in windows:
        scores = frame[f"log2_insulation_score_{win}"].to_numpy()
        finite = scores[np.isfinite(scores)]
        variance_rows.append({
            "window": win,
            "n_finite": finite.size,
            "variance": finite.var() if finite.size else np.nan,
        })
    variance = pd.DataFrame(variance_rows)
    variance_facts = {"sample": obj.facts["sample"], "source_matrix": obj.object_id}
    return outputs(
        {
            "track": write_table(ctx, "track/insulation.parquet", sorted_table(frame), meta),
            "variance": write_table(ctx, "variance/insulation_variance.parquet", variance, variance_facts),
        },
        facts={"track": dict(facts, matrix=obj.object_id), "variance": variance_facts},
        stats={"settings": settings},
    )

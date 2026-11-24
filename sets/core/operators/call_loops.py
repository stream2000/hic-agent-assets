"""Standard loop caller; scientific detection is the existing cooltools backend."""
from types import FunctionType

import cooler
import cooltools
import numpy as np
import pandas as pd
from scipy.stats import poisson

from ._common import COORDS, identity, one, outputs, read_table, with_identity, write_table
from ._columns import column_of
from .measure_features import feature_ids
from .overview_science import BEDPE, view_for


# From the core set's loop_call.py (the retired loop_call verb), unchanged.
def _thresholds_pandas3(gw_hist, fdr):
    """cooltools 0.7 thresholds with the intended all-NA high-count fallback.

    pandas 3 changed idxmin(all-NA) from NaN to an exception, making the
    library's following fillna(high) unreachable. Scores, q-values and
    nonempty-column minima retain exactly the native operations.
    """
    thresholds, qvalues = {}, {}
    for name, hist in gw_hist.items():
        cumulative = hist.iloc[::-1].cumsum(axis=0).iloc[::-1]
        unit = pd.DataFrame().reindex_like(cumulative)
        for interval in cumulative.columns:
            unit[interval] = poisson.sf(cumulative.index.to_numpy(), interval.right)
        unit = cumulative.iloc[0, :] * unit
        high = cumulative.index.max() + 1
        difference = ((fdr * cumulative) - unit).cummax()
        positive = difference.mask(difference < 0)
        supported = positive.columns[positive.notna().any()]
        thresholds[name] = positive[supported].idxmin().reindex(positive.columns).fillna(high).astype(np.int64)
        qvalues[name] = (unit / cumulative).cummin()
        qvalues[name] = qvalues[name].mask(qvalues[name] > 1.0, 1.0)
        thresholds[name].index = pd.IntervalIndex(thresholds[name].index)
    return thresholds, qvalues


def dots_callable():
    """Override only a private function-global copy; never mutate library globals."""
    native = cooltools.dots
    if cooltools.__version__ != "0.7.0" or int(pd.__version__.split(".")[0]) < 3:
        return native, None
    globals_ = dict(native.__globals__, determine_thresholds=_thresholds_pandas3)
    compatible = FunctionType(native.__code__, globals_, native.__name__, native.__defaults__, native.__closure__)
    compatible.__kwdefaults__ = native.__kwdefaults__
    return compatible, "cooltools-0.7.0/pandas-3 all-NA idxmin fallback"


def run(ctx, inputs, params):
    obj, expected = one(inputs, "matrix"), one(inputs, "expected")
    clr = cooler.Cooler(obj.uri)
    caller, compatibility = dots_callable()
    keys = ["expected_value_col", "max_loci_separation", "max_nans_tolerated", "n_lambda_bins",
            "lambda_bin_fdr", "clustering_radius", "cluster_filtering", "tile_size"]
    # The cis expected records the exact region coordinates it supplied to cooltools.
    regions = expected.facts.get("view_regions") if params["view"] == "arms" else None
    view = (pd.DataFrame(regions, columns=COORDS + ["name"]) if regions is not None
            else view_for(clr, ctx, obj, params, exclude_all_n_arms=False))
    table = read_table(expected.path)[0]
    params = {**params, "expected_value_col": column_of(table.columns, params["expected_value_col"])}
    raw = caller(clr, table, view_df=view,
                 clr_weight_name=params["weight"], nproc=ctx.nproc, **{k: params[k] for k in keys})
    loops = raw.loc[raw.chrom1.eq(raw.chrom2) & raw.chrom1.isin(params["chroms"] or clr.chromnames), BEDPE].copy()
    loops["feature_id"] = feature_ids(loops)
    facts = dict(sample=obj.facts["sample"], condition=obj.facts["condition"], source_matrix=obj.object_id,
                 called_on=[dict(sample=obj.facts["sample"], condition=obj.facts["condition"], matrix=obj.object_id,
                                 members=obj.facts.get("members", [obj.facts["sample"]]))],
                 derivation=dict(method="cooltools.dots", bin_size=int(clr.binsize), coordinate_system="0-based half-open",
                                 parameters=params, compatibility=compatibility))
    sampling = obj.facts.get("sampling") or {}
    if sampling.get("scope") == "chromosome_cis":
        counts = sampling["counts"].values()
        facts["matched_cis_contacts"] = sum(chrom["realized"] for chrom in counts)
        facts["target_cis_contacts"] = sum(chrom["effective_target"] for chrom in counts)
    path = write_table(ctx, "loops.parquet", loops, facts)
    loops[BEDPE].to_csv(ctx.staging / "loops.bedpe", sep="\t", index=False, header=False)
    write_table(ctx, "loop_tests.parquet", raw, facts)
    distances = (loops.start2 + loops.end2 - loops.start1 - loops.end1) / 2
    summary = pd.DataFrame([dict(sample=obj.facts["sample"], condition=obj.facts["condition"], metric=metric, value=value)
                            for metric, value in [("loop_count", len(loops)),
                                                  ("loop_length_median_bp", float(distances.median()) if len(loops) else np.nan)]])
    # A depth draw gets its own subdirectory and the branch / depth_seed columns; the main result keeps its own.
    seed, key = params.get("depth_seed"), params.get("result_key") or ""
    if key == "fixed_reference":
        summary["view"] = params["view"]
    if seed is not None or key:
        summary = with_identity(summary, identity(params))
    where = (ctx.staging / "result" / "call_loops" / (f"depth_seed{seed}" if seed is not None else key)
             / obj.facts["sample"])
    where.mkdir(parents=True, exist_ok=True)
    summary_path = write_table(ctx, str((where / "summary.parquet").relative_to(ctx.staging)), summary, facts, tsv=True)
    return outputs({"loops": path, "summary": summary_path}, facts={"loops": facts, "summary": facts}, stats={"n_loops": len(loops),
        # cooltools.dots returns the unclustered pixels when clustering_radius is 0/None, before any filtering.
        **({"unused_params": {"cluster_filtering": "clustering_radius is 0: no clustering, so cooltools does no post-clustering filtering"}}
           if not params["clustering_radius"] else {})})

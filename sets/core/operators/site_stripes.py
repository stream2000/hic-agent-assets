"""Fixed-flank, on-diagonal O/E pileups and their directional profiles."""
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from ._common import COORDS, in_data_spelling, one, outputs, read_table, write_table
from ._columns import column_of

IMAGE_SCRIPT = Path(__file__).with_name("site_stripes_image.py")
DIRECTORY = "result/site_stripe_profile"


def read_sites(obj, params):
    """Read coordinates together with the columns kept by the interval importer."""
    sites = read_table(obj.path)[0]
    columns = {params[key] for key in ("site_rank_column", "site_summit_column", "site_strand_column")
               if params[key] is not None}
    missing = {column for column in columns if column_of(sites.columns, column) not in sites}
    side = obj.path.with_name("annotations.parquet")
    if missing and side.is_file():
        annotations = read_table(side)[0]
        mapping = obj.facts.get("derivation", {}).get("options", {}).get("columns") or {}
        for column in sorted(missing):
            source = str(mapping.get(column, column))
            if source in annotations:
                sites[column] = annotations[source].to_numpy()
    return sites


def select_anchors(sites, params):
    """Rank the supplied set before restricting to the analysis chromosomes."""
    top_n = params["site_top_n"]
    named = lambda key: None if params[key] is None else column_of(sites.columns, params[key])
    rank, summit, strand = named("site_rank_column"), named("site_summit_column"), named("site_strand_column")
    required = [column for column in (rank, summit, strand) if column is not None]
    if missing := set(required) - set(sites):
        raise ValueError(f"anchor set is missing columns {sorted(missing)}")
    if (top_n is None) != (rank is None) or (top_n is not None and top_n < 1):
        raise ValueError("give site_top_n > 0 and site_rank_column together")
    sites = sites.copy()
    if top_n is not None:
        score = pd.to_numeric(sites[rank], errors="coerce")
        if not np.isfinite(score).all():
            raise ValueError(f"site_rank_column {rank!r} must contain finite numbers")
        sites = (sites.assign(_rank=score)
                 .sort_values(["_rank", *COORDS], ascending=[False, True, True, True], kind="stable")
                 .head(top_n))
    if summit is None:
        center = (sites.start + sites.end) // 2
    else:
        offset = pd.to_numeric(sites[summit], errors="coerce")
        if not (offset.ge(0) & offset.lt(sites.end - sites.start) & offset.mod(1).eq(0)).all():
            raise ValueError(f"site_summit_column {summit!r} must contain integer offsets inside the selected intervals")
        center = sites.start + offset.astype("int64")
    anchors = sites[["chrom"]].assign(start=center, end=center + 1)
    if strand is not None:
        if not sites[strand].isin(["+", "-"]).all():
            raise ValueError(f"site_strand_column {strand!r} must contain + or - for each selected site")
        anchors["strand"] = sites[strand]
    return anchors


def profiles_from(matrix, counts, bin_size):
    middle = len(matrix) // 2
    distances = np.arange(1, middle + 1)
    return pd.DataFrame({
        "direction": np.repeat(["5prime", "3prime"], middle),
        "distance_bp": np.tile(distances * bin_size, 2),
        "value": np.r_[matrix[middle, middle - distances], matrix[middle + distances, middle]],
        "n_valid": np.r_[counts[middle, middle - distances], counts[middle + distances, middle]],
    })


REACH_FLAGS = ("reached", "censored", "not_above_level", "no_finite_profile")


def stripe_reach(distance_bp, value, level, window):
    """The distance at which one directional profile falls to `level`, and how that reading was made.

    The profile is smoothed with a centred running mean of `window` bins (every bin of the window has to be finite).
    The reading starts at the highest smoothed bin and takes the first bin after it whose smoothed value is at or
    below `level`. Flags: reached; censored (the profile stays above the level up to its last supported distance, so
    the distance given is that last distance, a lower bound); not_above_level (the highest smoothed value is already at
    or below the level, there is nothing to fall from; no distance); no_finite_profile (no smoothed bin; no distance).
    """
    smooth = pd.Series(np.asarray(value, dtype=float)).rolling(window, center=True, min_periods=window).mean().to_numpy()
    supported = np.flatnonzero(np.isfinite(smooth))
    if not supported.size:
        return np.nan, "no_finite_profile"
    peak = supported[np.argmax(smooth[supported])]
    if smooth[peak] <= level:
        return np.nan, "not_above_level"
    later = supported[supported > peak]
    below = later[smooth[later] <= level]
    if below.size:
        return float(distance_bp[below[0]]), "reached"
    return float(distance_bp[supported[-1]]), "censored"


def check_reach_params(level, window):
    if not np.isfinite(level) or level <= 0:
        raise ValueError("site_reach_level must be a positive O/E level")
    if window < 1 or window % 2 == 0:
        raise ValueError("site_reach_window_bins must be an odd number of bins")


def with_reach(profiles, level, window):
    """Add `reach_bp` and `reach_flag` to every row of each direction's profile (one reading per direction)."""
    reading = {direction: stripe_reach(frame.distance_bp.to_numpy(), frame.value.to_numpy(), level, window)
               for direction, frame in profiles.sort_values("distance_bp", kind="stable").groupby("direction", sort=False)}
    return profiles.assign(reach_bp=profiles.direction.map(lambda d: reading[d][0]).astype(float),
                           reach_flag=profiles.direction.map(lambda d: reading[d][1]))


def run(ctx, inputs, params):
    obj, sites = one(inputs, "matrix"), one(inputs, "sites")
    expected, meta = read_table(one(inputs, "expected").path)
    clr = cooler.Cooler(obj.uri)
    bin_size = int(clr.binsize)
    flank = params["flank"]
    if flank < bin_size or flank % bin_size:
        raise ValueError("site_flank must be a positive multiple of the bin size")
    if params["min_diag"] < 0:
        raise ValueError("site_ignore_diags must be nonnegative")
    level, window = params["reach_level"], params["reach_window_bins"]
    check_reach_params(level, window)
    mask = max(params["min_diag"], meta["ignore_diags"])
    if meta["weight_column"] != params["weight"]:
        raise ValueError("pileup weights must match the distance expected's weights")

    anchors = select_anchors(read_sites(sites, params), params)
    view = pd.DataFrame(meta["view_regions"], columns=[*COORDS, "name"])
    chromsizes = clr.chromsizes.to_dict()
    anchors = in_data_spelling(ctx, obj, anchors, "stripe anchor set", names=chromsizes)
    anchors = anchors.loc[anchors.chrom.isin(view.chrom)].copy()
    n_anchors = len(anchors)
    last_bin = (anchors.chrom.map(chromsizes) - 1) // bin_size
    center = anchors.start // bin_size
    half = flank // bin_size
    anchors = anchors.loc[(center >= half) & (center + half <= last_bin)]
    if anchors.empty:
        raise ValueError("no selected anchor has a complete stripe window on the analysed chromosomes")

    view = view.loc[view.chrom.isin(anchors.chrom)]
    column = column_of(expected.columns, params["expected_value_col"])
    expected = expected.loc[expected.region1.isin(view.name)].copy()
    expected[column] = expected[column].where(np.isfinite(expected[column]) & (expected[column] > 0))

    ctx.tmp.mkdir(parents=True, exist_ok=True)
    bed, viewfile, expfile, dump = (
        ctx.tmp / name for name in ("anchors.tsv", "view.tsv", "expected.tsv", "stripe.npz")
    )
    anchors.to_csv(bed, sep="\t", index=False)
    view.to_csv(viewfile, sep="\t", index=False)
    expected.to_csv(expfile, sep="\t", index=False)
    fields = dict(script=IMAGE_SCRIPT, cool=obj.uri, bed=bed, view=viewfile, expected=expfile,
                  flank=flank, weight=params["weight"], ignore_diags=mask, expected_col=column, out=dump)
    ctx.container.run("pileup", fields, read=[Path(obj.uri.split("::", 1)[0]), IMAGE_SCRIPT.parent])
    with np.load(dump) as data:
        matrix, counts, n_windows = data["matrix"], data["counts"], int(data["n"])
    offsets = np.arange(-half, half + 1) * bin_size
    offsets_row, offsets_col = np.meshgrid(offsets, offsets, indexing="ij")
    cells = pd.DataFrame(dict(offset_row_bp=offsets_row.ravel(), offset_col_bp=offsets_col.ravel(),
                              value=matrix.ravel(), n_valid=counts.ravel()))
    profiles = with_reach(profiles_from(matrix, counts, bin_size), level, window)
    facts = {key: obj.facts[key] for key in ("sample", "condition")}
    files = {name: write_table(ctx, f"{DIRECTORY}/{facts['sample']}/{name}.parquet",
                               frame.assign(**facts), facts, tsv=True)
             for name, frame in (("aggregate", cells), ("profiles", profiles))}
    return outputs(files, {name: facts for name in files},
                   stats={"anchors_on_chromosomes": n_anchors, "windows_piled": n_windows,
                          "effective_params": {"min_diag": mask, "reach_level": level, "reach_window_bins": window},
                          "unused_params": {
                              name: "site_stripes uses the anchor set and the supplied expected table"
                              for name in params.keys() - {
                                  "method", "flank", "min_diag", "weight", "expected_value_col", "reach_level", "reach_window_bins",
                                  "site_top_n", "site_rank_column", "site_summit_column", "site_strand_column",
                              }
                          }})

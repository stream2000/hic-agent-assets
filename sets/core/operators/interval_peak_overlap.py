"""One overlap flag per boundary after expansion and chromosome clipping."""
import bioframe
import numpy as np
import pandas as pd

from ._common import COORDS, _chromnames, chromsizes, describe, match_chromosomes, one, output, read_table, require_shared_chroms, write_table


def overlap_flags(boundaries, peaks, chromsizes, flank_bins, bin_size, what=("the boundaries", "the peaks")):
    # Chromosomes spelled differently on the two sides (chr9 / 9) would give no overlap and no error.
    require_shared_chroms(boundaries, peaks, *what)
    if len(boundaries):
        _chromnames.require_shared(pd.unique(boundaries.chrom.astype(str)), list(dict(chromsizes)), what[0],
                                   "the assembly's chromosome sizes table", twins=False)
    expanded = bioframe.expand(boundaries[COORDS], pad=flank_bins * bin_size)
    view = pd.DataFrame([(chrom, 0, int(size), chrom) for chrom, size in chromsizes.items()],
                        columns=COORDS + ["name"])
    windows = bioframe.trim(expanded, view_df=view)
    flags = np.zeros(len(boundaries), dtype=bool)
    if len(boundaries) and len(peaks):
        pairs = bioframe.overlap(windows, peaks[COORDS], how="inner", return_index=True)
        flags[pairs["index"].to_numpy(dtype=int)] = True
    return windows, flags


def run(ctx, inputs, params):
    intervals, peaks = one(inputs, "intervals"), one(inputs, "peaks")
    bounds, peak_table = (read_table(obj.path)[0][COORDS].reset_index(drop=True)
                          for obj in (intervals, peaks))
    peak_table = match_chromosomes(bounds, peak_table, intervals, peaks)
    sizes = chromsizes(ctx, intervals, frame=bounds)
    windows, flags = overlap_flags(bounds, peak_table, sizes, params["flank_bins"], params["bin_size"],
                                   (describe(intervals), describe(peaks)))
    frame = bounds.copy()
    frame["boundary_index"] = np.arange(len(frame))
    frame[["window_start", "window_end"]] = windows[["start", "end"]].to_numpy()
    frame["overlaps"] = flags
    frame["excluded"] = ~flags
    n = len(frame)
    facts = dict(left=intervals.object_id, right=peaks.object_id,
                 reference=intervals.facts["reference"], flank_bins=params["flank_bins"],
                 bin_size=params["bin_size"], pad_bp=params["flank_bins"] * params["bin_size"],
                 clipping="bioframe.expand then trim to ctx.references chromsizes",
                 coordinate_system="0-based half-open", count_unit="one flag per input boundary",
                 n_boundaries=n, n_overlapping=int(flags.sum()), n_excluded=int((~flags).sum()),
                 fraction_overlapping=float(flags.mean()) if n else None,
                 fraction_excluded=float((~flags).mean()) if n else None)
    return output("overlap", write_table(ctx, "overlap.parquet", frame, facts, tsv=True),
                  facts=facts, stats={"n_boundaries": n, "n_overlapping": int(flags.sum())})

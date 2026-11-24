"""Replicate-reproducible peaks by the ENCODE naive-overlap rule, computed with bioframe.

A peak of one replicate is kept when, in every other replicate, some peak overlaps it by at
least `min_overlap_fraction` of either peak's length (ENCODE ChIP-seq pipeline naive overlap:
overlap/len_a >= 0.5 or overlap/len_b >= 0.5). Kept peaks of all replicates are merged with
bioframe.merge (bedtools merge), so the result does not depend on replicate order."""
import bioframe
import numpy as np
import pandas as pd

from ._common import COORDS, match_chromosomes, one, output, read_table, sorted_table, write_table


def supported(peaks, other, min_overlap_fraction):
    flag = np.zeros(len(peaks), dtype=bool)
    if len(peaks) and len(other):
        pairs = bioframe.overlap(peaks, other, how="inner", return_index=True, return_overlap=True)
        overlap = pairs.overlap_end - pairs.overlap_start
        enough = ((overlap >= min_overlap_fraction * (pairs.end - pairs.start))
                  | (overlap >= min_overlap_fraction * (pairs.end_ - pairs.start_)))
        flag[pairs.loc[enough, "index"].to_numpy(dtype=int)] = True
    return flag


def reproducible(replicates, min_overlap_fraction=0.5):
    replicates = [r[COORDS].reset_index(drop=True) for r in replicates]
    kept = []
    for i, peaks in enumerate(replicates):
        flag = np.ones(len(peaks), dtype=bool)
        for j, other in enumerate(replicates):
            if i != j:
                flag &= supported(peaks, other, min_overlap_fraction)
        kept.append(peaks.loc[flag])
    frame = pd.concat(kept, ignore_index=True)
    if frame.empty:
        return frame
    return sorted_table(bioframe.merge(frame)[COORDS])


def run(ctx, inputs, params):
    first, second = one(inputs, "first"), one(inputs, "second")
    left = read_table(first.path)[0]
    right = match_chromosomes(left, read_table(second.path)[0], first, second)
    frame = reproducible([left, right], params["min_overlap_fraction"])
    facts = {**first.facts, "source": [first.object_id, second.object_id],
             "consensus_method": "ENCODE naive overlap (>= min_overlap_fraction of either peak) "
                                 "in every other replicate; supported peaks merged (bioframe.merge)",
             "min_overlap_fraction": params["min_overlap_fraction"],
             "coordinate_system": "0-based half-open"}
    return output("peaks", write_table(ctx, "peaks.parquet", frame, facts), facts=facts,
                  stats={"n_peaks": len(frame)})

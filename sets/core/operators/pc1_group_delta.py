"""Two-condition comparison with complete-replicate means and sign consensus."""
import numpy as np
import pandas as pd

from ._common import (COORDS, align_chromosomes, coordinates, data_chroms, finite, output, read_table,
                                      sorted_table, two_conditions, write_table, write_json)


def run(ctx, inputs, params):
    tracks = inputs["tracks"]
    a, b = two_conditions([t.facts["condition"] for t in tracks], params["reference_condition"])
    tables, groups = [], {a: [], b: []}
    grid = None
    for index, obj in enumerate(tracks):
        frame, _ = read_table(obj.path)
        frame = coordinates(frame)[COORDS + ["E1"]]
        frame = frame.loc[~frame.chrom.isin(params.get("exclude_chroms", []))]
        if grid is None:
            grid = frame[COORDS]
        else:
            frame = align_chromosomes(grid, frame, data_chroms(tracks[0]), data_chroms(obj))
        col = f"replicate_{index}"
        frame[col] = finite(frame.pop("E1"))
        tables.append(frame.set_index(COORDS))
        groups[obj.facts["condition"]].append(col)
    aligned = pd.concat(tables, axis=1, join="outer").reset_index()
    aligned = sorted_table(aligned)
    result = aligned[COORDS].copy()
    signs = {}
    for condition in (a, b):
        values = aligned[groups[condition]]
        result[f"pc1_{condition}"] = values.mean(axis=1, skipna=False)
        signs[condition] = np.where((values > 0).all(axis=1), 1,
                                    np.where((values < 0).all(axis=1), -1, 0))
    result["delta"] = result[f"pc1_{b}"] - result[f"pc1_{a}"]
    directions = np.where((signs[a] == 1) & (signs[b] == -1), "A_to_B",
                          np.where((signs[a] == -1) & (signs[b] == 1), "B_to_A", ""))
    segments = []
    for row, direction in zip(result.itertuples(index=False), directions):
        if not direction:
            continue
        if (segments and segments[-1]["chrom"] == row.chrom and
                segments[-1]["end"] == row.start and segments[-1]["direction"] == direction):
            segments[-1]["end"] = row.end
            segments[-1]["n_bins"] += 1
        else:
            segments.append(dict(chrom=row.chrom, start=row.start, end=row.end,
                                 direction=direction, n_bins=1))
    segment_frame = pd.DataFrame(segments, columns=COORDS + ["direction", "n_bins"])
    for col in ("start", "end", "n_bins"):
        segment_frame[col] = segment_frame[col].astype("int64")
    write_table(ctx, "segments.parquet", segment_frame, tsv=True)
    excluded = [{"unit": chrom, "reason": "excluded by upstream checks", "rule": ""}
                for chrom in sorted(set(params.get("exclude_chroms", [])))]
    summary = {"n_bins": len(result), "n_valid": int(np.isfinite(result.delta).sum()),
               "n_segments": len(segments), "reference_condition": a, "comparison_condition": b}
    write_json(ctx, "summary.json", summary)
    return output("delta", write_table(ctx, "delta.parquet", result, tsv=True),
                  facts={"excluded": excluded}, stats={"n_segments": len(segments)})

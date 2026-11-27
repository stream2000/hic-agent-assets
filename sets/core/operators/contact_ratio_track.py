#!/usr/bin/env python3
"""Per-bin A/B interaction ratio or raw local/distal ratio in the assets image."""

import json
from pathlib import Path
import sys

import cooler
import numpy as np
import pandas as pd
from scipy.signal import convolve, correlate

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _chromnames
    from _columns import column_of
else:
    from . import _chromnames
    from ._columns import column_of


ROW_CHUNK = 256
COORDS = ["chrom", "start", "end"]
DEFAULT_LABEL_COLUMN = "compartment"


def read_baseline(obj, column):
    path = Path(obj["path"])
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep="\t")
    column = column_of(table.columns, column)
    if column not in table and column == DEFAULT_LABEL_COLUMN and "E1" in table:
        column = "E1"      # an eigenvector track (the pooled control's E1): positive = A, read by sign like any oriented score
    if column not in table:
        raise ValueError(f"Baseline compartment track has no {column!r} column")
    values = table[column]
    scores = pd.to_numeric(values, errors="coerce").to_numpy(float)
    labels = values.astype("string").str.strip().str.upper().fillna("").to_numpy(dtype=str)
    if (values.notna() & np.isnan(scores) & ~np.isin(labels, ["A", "B", "", "NA", "NAN", "."])).any():
        raise ValueError(f"Baseline column {column!r} must contain A/B labels or signed compartment scores")
    table = table[COORDS].copy()
    table["compartment"] = np.select(
        [labels == "A", labels == "B", np.isfinite(scores) & (scores > 0),
         np.isfinite(scores) & (scores < 0)], ["A", "B", "A", "B"], default=""
    )
    if table.duplicated(COORDS).any():
        raise ValueError("Baseline compartment track has duplicate coordinates. Supply one reference track.")
    return table


def cis_pixels(matrix, chrom):
    """Read only stored cis pixels. Each off-diagonal contact is present once."""
    begin, end = matrix.extent(chrom)
    selector = matrix.matrix(balance=False, as_pixels=True)
    for lo in range(begin, end, ROW_CHUNK):
        pixels = selector[lo:min(lo + ROW_CHUNK, end), lo:end]
        yield (pixels.bin1_id.to_numpy() - begin, pixels.bin2_id.to_numpy() - begin,
               pixels["count"].to_numpy(dtype=float))


def ab_track(matrix, chrom, bins, baseline, params, baseline_lengths=None):
    source = baseline.chrom.astype(str)
    aliases = _chromnames.rename(source.unique(), matrix.chromsizes.to_dict(), baseline_lengths)
    aligned = baseline.assign(chrom=source.replace(aliases))
    labels = bins[COORDS].astype({"chrom": str}).merge(
        aligned, on=COORDS, how="left", validate="one_to_one")["compartment"]
    if labels.isna().all():
        raise ValueError(f"No baseline bin coordinates matched. Grid chromosome: {chrom!r}. "
                         f"Baseline chromosomes: {_chromnames.show(source)}. Check assembly and bin size.")
    labels = labels.fillna("").to_numpy(dtype=str)
    weights = bins[params["weight"]].to_numpy(float)
    valid = np.isfinite(weights) & (weights > 0)
    size = len(bins)
    min_distance = params["ab_min_distance_bp"]
    min_lag = (min_distance + matrix.binsize - 1) // matrix.binsize
    # Respect the balancing mask even if the caller asks for a shorter separation.
    # library choice [A184]
    min_lag = max(min_lag, int(matrix._load_attrs(f"bins/{params['weight']}").get("ignore_diags", 2)))
    opportunities = np.rint(correlate(valid.astype(float), valid.astype(float), mode="full")[size - 1:])
    totals = np.zeros(size)
    for i, j, raw in cis_pixels(matrix, chrom):
        use = valid[i] & valid[j]
        totals += np.bincount((j - i)[use], weights=(raw * weights[i] * weights[j])[use], minlength=size)
    lag_ok = (np.arange(size) >= min_lag) & (totals > 0) & (opportunities > 0)
    expected = np.divide(totals, opportunities, where=lag_ok, out=np.ones(size))
    # Convolve class masks with eligible distances to include valid implicit zero pixels.
    kernel = np.r_[lag_ok[:0:-1], lag_ok].astype(float)
    masks = [(labels == label) & valid for label in ("A", "B")]
    divisors = [np.rint(convolve(mask.astype(float), kernel, mode="same")) for mask in masks]
    sums = np.zeros((2, size))
    for i, j, raw in cis_pixels(matrix, chrom):
        use = valid[i] & valid[j] & lag_ok[j - i]
        i, j, raw = i[use], j[use], raw[use]
        oe = raw * weights[i] * weights[j] / expected[j - i]
        off = i != j
        for k, mask in enumerate(masks):
            sums[k] += np.bincount(i, weights=oe * mask[j], minlength=size)
            sums[k] += np.bincount(j[off], weights=(oe * mask[i])[off], minlength=size)
    means = np.divide(sums, divisors, where=valid & (np.asarray(divisors) > 0),
                      out=np.full(sums.shape, np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((means > 0).all(axis=0), np.log2(means[0]) - np.log2(means[1]), np.nan)
    return bins[COORDS].assign(compartment=labels, mean_oe_a=means[0], mean_oe_b=means[1],
                               ratio=ratio, abs_ratio=np.abs(ratio))


def subtract_smooth(values, starts, width):
    finite = np.isfinite(values)
    positions = starts[finite]
    values_finite = values[finite]
    left = np.searchsorted(positions, positions - width // 2, side="left")
    right = np.searchsorted(positions, positions + width // 2, side="right")
    prefix_sum = np.r_[0.0, np.cumsum(values_finite)]
    values[finite] -= (prefix_sum[right] - prefix_sum[left]) / (right - left)


def local_distal_track(matrix, chrom, bins, params):
    begin, end = matrix.extent(chrom)
    cutoff = params["local_distance_bp"]
    genome = params["oci_distal_scope"] == "genome"
    if not genome and params["oci_distal_scope"] != "cis":
        raise ValueError("oci_distal_scope must be genome or cis")
    if genome and cutoff is not None:
        raise ValueError("oci_distal_scope=genome uses all cis contacts. Set local_distance_bp to null.")
    if not genome and (cutoff is None or cutoff <= 0):
        raise ValueError("oci_distal_scope=cis requires positive local_distance_bp (20000000 for Fig. S1E–F).")
    local, distal, total = np.zeros((3, len(bins)), dtype=np.int64)
    selector = matrix.matrix(balance=False, sparse=True)
    for lo in range(begin, end, ROW_CHUNK):
        hi = min(lo + ROW_CHUNK, end)
        block = selector[lo:hi, :].tocoo()
        cis = (block.col >= begin) & (block.col < end)
        if genome:
            local_pixels, distal_pixels = cis, ~cis
        else:
            separation = np.abs(block.row + lo - block.col) * matrix.binsize
            # library choice [A175]
            local_pixels = cis & (separation < cutoff)
            distal_pixels = cis & (separation >= cutoff)
        rows = block.row + lo - begin
        np.add.at(total, rows, block.data)
        np.add.at(local, rows[local_pixels], block.data[local_pixels])
        np.add.at(distal, rows[distal_pixels], block.data[distal_pixels])
    cap = params["oci_max_count"]
    value = params.get("oci_value", "local_over_distal")
    if value == "local_over_distal":
        keep = (total > 0) & (distal > 0)
    elif value == "distal_percent":
        # SeqMonk HiCCisTransQuantitation: 100 * distal / (local + distal); a window with neither is removed
        # (Chandra 2015 removes empty windows), a window with no distal contacts is 0.
        keep = (local + distal) > 0
    else:
        raise ValueError("oci_value must be local_over_distal or distal_percent")
    if cap is not None:
        keep &= total <= cap
    if value == "local_over_distal":
        raw = np.divide(local, distal, where=keep, out=np.full(len(bins), np.nan))
    else:
        raw = np.divide(100.0 * distal, local + distal, where=keep, out=np.full(len(bins), np.nan))
    ratio = raw.copy()
    if params["oci_center_chrom"] and keep.any():
        ratio -= np.median(ratio[keep])
    if params["oci_smoothing_bp"]:
        subtract_smooth(ratio, bins.start.to_numpy(), params["oci_smoothing_bp"])
    return bins[COORDS].assign(local_count=local, distal_count=distal, total_count=total,
                               raw_ratio=raw, ratio=ratio)


def ab_summary(track):
    rows = []
    for label in ("A", "B"):
        part = track.loc[track.compartment == label, "ratio"]
        rows.append({"compartment": label, "n_bins": len(part), "n_valid": int(part.count()),
                     "mean_ratio": part.mean(), "median_ratio": part.median(),
                     "mean_abs_ratio": part.abs().mean(), "median_abs_ratio": part.abs().median()})
    return pd.DataFrame(rows)


def main(path):
    job = json.loads(Path(path).read_text())
    params = job["params"]
    obj, = job["inputs"]["matrix"]
    sample = obj["facts"].get("sample")
    condition = obj["facts"].get("condition")
    uri = obj["path"] + (f"::{obj['internal']}" if obj.get("internal") else "")
    matrix = cooler.Cooler(uri)
    if matrix.binsize is None or matrix.storage_mode != "symmetric-upper":
        raise ValueError("Contact ratios require a fixed-bin symmetric-upper cooler")
    mode = params.get("method", "ab")
    if mode == "ab":
        if params["ab_min_distance_bp"] < 0:
            raise ValueError("ab_min_distance_bp must be nonnegative")
        [baseline_input] = job["inputs"]["baseline"]
        baseline = read_baseline(baseline_input, params["ab_label_column"])
        baseline_ref = baseline_input["facts"].get("reference") or {}
        baseline_lengths = dict(baseline_ref.get("chroms") or ())
    elif mode == "oci":
        cap = params["oci_max_count"]
        if params["oci_smoothing_bp"] < 0 or (cap is not None and cap < 1):
            raise ValueError("Set a positive count cap and a nonnegative smoothing width")

    tracks = []
    for chrom in params["chroms"] or matrix.chromnames:
        bins = matrix.bins().fetch(chrom)
        if mode == "ab":
            tracks.append(ab_track(matrix, chrom, bins, baseline, params, baseline_lengths))
        else:
            tracks.append(local_distal_track(matrix, chrom, bins, params))
    track = pd.concat(tracks, ignore_index=True)
    track["feature_id"] = track.chrom.astype(str) + ":" + track.start.astype(str) + "-" + track.end.astype(str)
    out = Path(job["output_dir"])
    # One directory per sample: the jobs of a for_each step each write their own track, and the delivery merges
    # same-named tables in subdirectories into one long table (sample column) at the step's directory.
    name = ("ab_interaction_ratio" if mode == "ab" else
            "open_chromatin_index" if params.get("oci_value") == "distal_percent" else "local_distal_ratio")
    result_dir = Path("result") / name / str(sample or "")
    (out / result_dir).mkdir(parents=True, exist_ok=True)
    files = {"track": str(result_dir / "track.tsv")}
    track.assign(sample=sample, condition=condition).to_csv(out / files["track"], sep="\t", index=False)
    if mode == "ab":
        files["summary"] = str(result_dir / "summary.tsv")
        ab_summary(track).assign(sample=sample, condition=condition).to_csv(
            out / files["summary"], sep="\t", index=False
        )
    stats = {"n_valid": int(track.ratio.count())}
    if mode == "ab":
        stats["fraction_covered"] = float(track.compartment.isin(["A", "B"]).mean())
    Path(job["result"]).write_text(json.dumps({"files": files, "stats": stats}))


if __name__ == "__main__":
    main(sys.argv[1])

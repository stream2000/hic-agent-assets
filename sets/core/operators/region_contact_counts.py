"""Count unique raw Hi-C contacts for each input region."""
import cooler
import numpy as np
import pandas as pd

from ._chromnames import spell
from ._common import outputs, read_table, write_table

CHUNK = 1_000_000
COORDS = ["chrom", "start", "end"]
COUNTS = ["internal", "external_cis", "external_trans"]
RATES = [f"{name}_per_million" for name in COUNTS]
RATIO = "internal_over_external"
VALUES = COUNTS + ["total"] + RATES + [RATIO]
SOURCE = "region_source"
SHIFTS = {"plus1": 1, "minus1": -1}     # the region's edges moved one bin out / in (the sensitivity of the bin-membership rule)
WINDOW_COLUMNS = ["window_chrom", "window_start", "window_end", "domain_id", "chrom", "start", "end", "domain_length",
                  "fraction_of_domain_in_window", "fraction_of_window_covered", "counted"]


def interval_of(text):
    name, _, interval = text.strip().partition(":")
    start, _, end = interval.replace(",", "").replace("_", "").partition("-")
    return name, int(start), int(end)


def called_domains(domain_sets, windows, inside_fraction):
    """The called domains that touch each window (the table `domain_windows`) and, of those, the ones that lie at least
    `inside_fraction` of their length inside a window: these are counted beside the window."""
    domains = pd.concat([read_table(obj.path)[0][["feature_id", "chrom", "start", "end"]] for obj in domain_sets],
                        ignore_index=True)
    rows, counted = [], []
    for window in windows:
        name, lo, hi = interval_of(window)
        for domain in domains.loc[domains.chrom.astype(str).eq(name)].itertuples(index=False):
            inside = min(hi, domain.end) - max(lo, domain.start)
            if inside <= 0:
                continue
            length = domain.end - domain.start
            keep = inside / length >= inside_fraction
            rows.append({"window_chrom": name, "window_start": lo, "window_end": hi, "domain_id": domain.feature_id,
                         "chrom": domain.chrom, "start": int(domain.start), "end": int(domain.end),
                         "domain_length": int(length), "fraction_of_domain_in_window": inside / length,
                         "fraction_of_window_covered": inside / (hi - lo), "counted": bool(keep)})
            if keep:
                counted.append(f"{domain.chrom}:{int(domain.start)}-{int(domain.end)}")
    return pd.DataFrame(rows, columns=WINDOW_COLUMNS), counted


def region_bins(clr, bins, regions, membership, lengths, shift=0):
    """The bins each region holds, as (name, start, end, lo, hi, indexes) per region. `shift` moves both edges by that many
    bins outwards (negative: inwards) before the membership rule is applied; the first three fields are then the edges used."""
    chromsizes = clr.chromsizes.to_dict()
    selected = {}
    for region in regions:
        name, sep, interval = region.strip().partition(":")
        chrom = spell([name], chromsizes, lengths)[0]
        text = chrom + sep + interval.replace("_", "")
        _, start, end = cooler.util.parse_region(text, chromsizes)
        given = (start, end)
        if shift:
            start, end = max(0, start - shift * clr.binsize), min(int(chromsizes[chrom]), end + shift * clr.binsize)
        lo, hi = clr.extent(chrom)
        axis = bins.iloc[lo:hi]
        if membership == "midpoint":
            twice_midpoint = axis.start.astype("int64") + axis.end
            belongs = (2 * start <= twice_midpoint) & (twice_midpoint < 2 * end)
        else:
            belongs = (axis.start < end) & (axis.end > start)
        indexes = np.flatnonzero(belongs) + lo
        selected[region] = (name, given[0], given[1], lo, hi, indexes, start, end)
    return selected


def sample_counts(clr, regions, membership, lengths, shift=0):
    """(region, the row of its counts) for every region. With a `shift` every region is read at its edges moved by that many bins,
    in a separate pass over the pixels; a region with no bin left reads as missing."""
    bins = clr.bins()[["start", "end"]][:]
    selected = region_bins(clr, bins, regions, membership, lengths, shift)
    sums = {region: [0, 0, 0] for region in selected}
    total = 0
    with clr.open("r") as group:
        pixels = group["pixels"]
        size = len(pixels["count"])
        for start in range(0, size, CHUNK):
            chunk = slice(start, start + CHUNK)
            first = pixels["bin1_id"][chunk]
            second = pixels["bin2_id"][chunk]
            count = pixels["count"][chunk]
            if clr.storage_mode == "square":
                upper = first <= second
                first, second, count = first[upper], second[upper], count[upper]
            total += count.sum().item()
            for region, (_, _, _, lo, hi, indexes, _, _) in selected.items():
                if not len(indexes):
                    continue
                left, right = indexes[0], indexes[-1]
                inside1 = (left <= first) & (first <= right)
                inside2 = (left <= second) & (second <= right)
                internal = inside1 & inside2
                external = inside1 ^ inside2
                cis = (lo <= first) & (first < hi) & (lo <= second) & (second < hi)
                for i, mask in enumerate((internal, external & cis, external & ~cis)):
                    sums[region][i] += count[mask].sum().item()
    for region, (internal, cis, trans) in sums.items():
        if shift and not len(selected[region][5]):
            yield region, dict(zip(COORDS + VALUES, (*selected[region][:3], *[np.nan] * len(VALUES))),
                               used_start=selected[region][6], used_end=selected[region][7])
            continue
        rates = [value * 1_000_000 / total if total else np.nan for value in (internal, cis, trans)]
        ratio = internal / (cis + trans) if cis + trans else np.nan
        yield region, dict(zip(COORDS + VALUES, (*selected[region][:3], internal, cis, trans, total, *rates, ratio)),
                           **({"used_start": selected[region][6], "used_end": selected[region][7]} if shift else {}))


def run(ctx, inputs, params):
    windows = list(dict.fromkeys([*params["contact_regions"], *params["domain_windows"]]))
    if not windows:
        raise ValueError("Give at least one interval in contact_regions, as chrom:start-end in bp.")
    membership = params["region_membership"]
    named = list(params.get("region_windows") or ["midpoint"])
    unknown = [n for n in named if n != "midpoint" and n not in SHIFTS]
    if unknown:
        raise ValueError(f"region_windows names {unknown}; the readings are midpoint (the regions as given) and {sorted(SHIFTS)}")
    source = dict.fromkeys(windows, "window")
    domain_table = pd.DataFrame(columns=WINDOW_COLUMNS)
    if params["domain_windows"] and inputs["region_sets"]:
        domain_table, counted = called_domains(inputs["region_sets"], params["domain_windows"],
                                               params["domain_inside_fraction"])
        for text in counted:
            source.setdefault(text, "called_domain")
    regions = list(source)
    rows, shifted = [], []
    for obj in inputs["matrices"]:
        clr = cooler.Cooler(obj.uri or str(obj.path))
        reference = ctx.references.get(obj.facts["reference"]["assembly"], {})
        lengths = reference.get("chromsizes_lengths")
        for region, row in sample_counts(clr, regions, membership, lengths):
            rows.append({"sample": obj.facts["sample"], "condition": obj.facts["condition"],
                         "bin_size": clr.binsize, "membership": membership, **row, SOURCE: source[region]})
        # the same regions with their edges moved by one bin, beside (region_windows holding plus1 / minus1): the region as
        # given stays in the columns chrom, start, end, the edges used are used_start / used_end
        for name in (n for n in named if n in SHIFTS):
            for region, row in sample_counts(clr, regions, membership, lengths, SHIFTS[name]):
                shifted.append({"sample": obj.facts["sample"], "condition": obj.facts["condition"],
                                "bin_size": clr.binsize, "membership": membership, "region_window": name,
                                "edge_shift_bins": SHIFTS[name], **row, SOURCE: source[region]})
    samples = pd.DataFrame(rows)
    group = ["condition", *COORDS, "bin_size", "membership", SOURCE]
    grouped = samples.groupby(group, sort=False, dropna=False)
    conditions = grouped[VALUES].mean()
    conditions["n_samples"] = grouped.size()
    conditions["n_ratios"] = grouped[RATIO].count()
    # the shifted readings: one table of the samples and one of the condition means, only when asked (otherwise nothing is delivered)
    beside = bool(shifted)
    keys = ["condition", *COORDS, "bin_size", "membership", "region_window", "edge_shift_bins", "used_start", "used_end", SOURCE]
    side = pd.DataFrame(shifted, columns=["sample", "condition", "bin_size", "membership", "region_window", "edge_shift_bins",
                                          *COORDS, *VALUES, "used_start", "used_end", SOURCE])
    side_conditions = pd.DataFrame(columns=[*keys, *VALUES, "n_samples", "n_ratios"])
    if beside:
        grouped = side.groupby(keys, sort=False, dropna=False)
        side_conditions = grouped[VALUES].mean()
        side_conditions["n_samples"] = grouped.size()
        side_conditions["n_ratios"] = grouped[RATIO].count()
        side_conditions = side_conditions.reset_index()
    return outputs({
        "samples": write_table(ctx, "samples.parquet", samples, tsv=True),
        "conditions": write_table(ctx, "conditions.parquet", conditions.reset_index(), tsv=True),
        "domain_windows": write_table(ctx, "domain_windows.parquet", domain_table, tsv=True),
        "samples_shifted": write_table(ctx, "samples_shifted.parquet" if beside else "shifted_disabled.parquet", side, tsv=beside),
        "conditions_shifted": write_table(ctx, "conditions_shifted.parquet" if beside else "shifted_conditions_disabled.parquet",
                                          side_conditions, tsv=beside),
    })

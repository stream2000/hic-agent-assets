"""Place precomputed values, single-nucleus CPM or a two-library contrast on gene intervals."""

import math
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from ._common import one, output, read_table, write_table
from ._columns import column_of
from ._limits import InputFileError

LOCI = ["chrom", "start", "end", "gene_id", "strand"]


def copy_checked(source, target, name, chunk=1 << 20):
    """Copy a Matrix Market file, refusing NUL bytes: a text record never holds one, and SciPy's native reader can
    crash the process on them instead of raising (a recorded GEO archive). One pass, the copy already made."""
    lines = 0
    while block := source.read(chunk):
        if (at := block.find(b"\0")) >= 0:
            line = lines + block.count(b"\n", 0, at) + 1
            raise InputFileError(f"{name} is corrupt: a NUL byte at line {line}. The file is not a valid Matrix Market "
                                 "text file; this sample's counts cannot be read; other samples are unaffected.")
        lines += block.count(b"\n")
        target.write(block)


def pseudobulk(path, scratch):
    """Read a genes-by-nuclei Matrix Market archive and sum each gene."""
    with tarfile.open(path, "r:*") as bundle:
        members = {Path(m.name).name: m for m in bundle.getmembers() if m.isfile()}
        feature = "features.tsv" if "features.tsv" in members else "genes.tsv"
        try:
            with bundle.extractfile(members[feature]) as handle:
                ids = pd.read_csv(handle, sep="\t", header=None, usecols=[0], dtype=str)[0]
            with bundle.extractfile(members["barcodes.tsv"]) as handle:
                n_barcodes = sum(1 for _ in handle)
            matrix_file = scratch / "counts.mtx"
            with bundle.extractfile(members["matrix.mtx"]) as source, matrix_file.open("wb") as target:
                copy_checked(source, target, f"{path.name}: matrix.mtx")
        except KeyError as exc:
            raise InputFileError(f"{path.name}: archive is missing {exc.args[0]}") from exc
    with threadpool_limits(1):
        matrix = mmread(matrix_file)
    if matrix.shape != (len(ids), n_barcodes):
        raise InputFileError(f"{path.name}: matrix dimensions disagree with its feature and barcode tables")
    if ids.isna().any() or ids.duplicated().any():
        raise InputFileError(f"{path.name}: features must have unique gene IDs")
    if not np.issubdtype(matrix.dtype, np.integer) or matrix.min() < 0:
        raise InputFileError(f"{path.name}: Matrix Market values must be nonnegative integer counts")
    return pd.Series(np.asarray(matrix.sum(axis=1, dtype=np.int64)).ravel(), index=ids, name="count")


def cpm(counts, library_size):
    return counts * (1_000_000.0 / library_size)


def log_cpm(counts, library_size, mean_library_size, prior_count):
    """edgeR scales the prior by library size and adds twice that prior to the denominator."""
    prior = prior_count * library_size / mean_library_size
    log_size = math.log(library_size + 2 * prior)
    log_million, log_two = math.log(1_000_000.0), math.log(2.0)
    # Match edgeR's scalar log and subtraction order near a zero log-fold change.
    return (counts + prior).map(lambda count: (math.log(count) - log_size + log_million) / log_two
                                if count > 0 else math.nan)


def annotation_table(obj):
    table, _ = read_table(obj.path)
    side = obj.path.with_name("annotations.parquet")
    if side.exists():
        other, _ = read_table(side)
        table = table.join(other.drop(columns=table.columns.intersection(other.columns)))
    if "gene_id" not in table and "name" in table:
        table = table.rename(columns={"name": "gene_id"})
    return table[LOCI].astype({"gene_id": str})


def count_input(obj, scratch):
    record = obj.facts.get("count_archive") or {}
    if not record.get("path"):
        raise ValueError("Declare count_archive with its path on the RNA sample table")
    counts = pseudobulk(Path(record["path"]), scratch)
    library_size = int(counts.sum())
    if library_size == 0:
        raise ValueError(f"{Path(record['path']).name}: CPM requires a positive library size")
    return counts, library_size


def place(ctx, annotation, table, facts, stats, *, precomputed=False, strip_version=False):
    frame = table.rename_axis("gene_id")
    loci = annotation_table(annotation)
    key = loci["gene_id"]
    if strip_version:
        key = key.str.replace(r"\.\d+$", "", regex=True)
        frame = frame.set_axis(frame.index.str.replace(r"\.\d+$", "", regex=True))
    values = frame.loc[frame.index.notna() & (frame.index != "")]
    if precomputed and values.index.has_duplicates:
        duplicates = values.index[values.index.duplicated()].unique()[:5]
        raise ValueError(f"duplicate gene keys in the value table: {', '.join(duplicates)}")
    placed = loci.merge(values, left_on=key if strip_version else "gene_id", right_index=True,
                        sort=False, validate="many_to_one")
    matched = key.isin(values.index)
    n_placed = key[matched].nunique()
    stats.update(n_genes_in=len(frame), n_genes_placed=n_placed, n_unplaced=len(frame) - n_placed)
    if precomputed:
        stats["rows_left_out"] = {"values": stats["n_unplaced"], "annotation": int((~matched).sum())}
    facts = {**{k: annotation.facts[k] for k in ("assembly", "reference") if k in annotation.facts}, **facts}
    path = write_table(ctx, "result/expression/gene_table.parquet", placed, facts, tsv=True)
    return output("genes", path, facts, stats)


def run(ctx, inputs, params):
    sample = one(inputs, "counts")
    annotation = one(inputs, "annotation")
    methods = params["method"]
    sample_name = sample.facts.get("sample") or sample.object_id
    facts = {"sample": sample_name, "condition": sample.facts["condition"], "source": methods}
    if methods == "precomputed_values":
        frame, _ = read_table(sample.path)
        key, value = params["key"], column_of(frame.columns, params["value_column"])
        if key == value or value in LOCI or key not in frame or value not in frame:
            raise ValueError(f"Use distinct gene key and value columns, with a non-coordinate value column. "
                             f"Requested {key!r} and {value!r}; table columns: {list(frame.columns)}")
        table = frame.set_index(frame[key].astype("string"))[[value]]
        table[value] = pd.to_numeric(table[value], errors="raise")
        return place(ctx, annotation, table, facts, {"method": "Precomputed gene values"},
                     precomputed=True, strip_version=params["strip_version"])
    counts, size = count_input(sample, ctx.tmp)
    threshold = params["min_count"]
    sizes = {sample_name: size}
    stats = {"library_sizes": sizes}
    if methods == "pseudobulk_cpm":
        table = counts.to_frame().assign(value=cpm(counts, size))
        if threshold is not None:
            table = table.loc[table["count"] >= threshold]
        stats["method"] = "Pseudobulk sum and CPM"
    else:
        reference = one(inputs, "reference_counts")
        ref_counts, ref_size = count_input(reference, ctx.tmp)
        ref_name = reference.facts.get("sample") or reference.object_id
        reference_condition = reference.facts["condition"]
        if facts["condition"] == reference_condition:
            raise ValueError("Choose archives of two different conditions for the log-CPM contrast")
        if params["reference_condition"] is not None and reference_condition != params["reference_condition"]:
            raise ValueError(f"Reference RNA archive is of {reference_condition}; expected {params['reference_condition']}")
        sizes[ref_name] = ref_size
        both = counts.index.intersection(ref_counts.index)
        stats["genes_in_one_library_only"] = len(counts) + len(ref_counts) - 2 * len(both)
        counts, ref_counts = counts.loc[both], ref_counts.loc[both]
        prior = params["prior_count"]
        mean_size = (size + ref_size) / 2
        treated_logcpm = log_cpm(counts, size, mean_size, prior)
        reference_logcpm = log_cpm(ref_counts, ref_size, mean_size, prior)
        table = pd.DataFrame({"count": counts, "reference_count": ref_counts,
                              "treated_log_cpm": treated_logcpm, "reference_log_cpm": reference_logcpm,
                              "log2FoldChange": treated_logcpm - reference_logcpm})
        if threshold is not None:
            table = table.loc[table[["count", "reference_count"]].max(axis=1) >= threshold]
        facts["reference_condition"] = reference_condition
        stats.update(method=f"Log-CPM difference, no replicates, prior count {prior:g}, no test",
                     contrast=f"{facts['condition']} vs {reference_condition}")
    out = place(ctx, annotation, table, facts, stats)
    if methods == "pseudobulk_logcpm" and params.get("reference_archive"):
        out.facts["genes"]["reference_archive"] = params["reference_archive"]
    return out

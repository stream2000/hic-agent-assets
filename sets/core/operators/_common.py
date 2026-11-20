"""Operator-local table utilities; no workspace or identity-record access."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hicagent.asset_api import StepOutput

from . import _chromnames

COORDS = ["chrom", "start", "end"]
_META = b"hicagent.operator"


def one(inputs, slot):
    items = inputs[slot]
    if len(items) != 1:
        raise ValueError(f"{slot} requires exactly one input")
    return items[0]


def read_table(path):
    path = Path(path)
    if path.suffix == ".parquet":
        table = pq.read_table(path)
        meta = json.loads((table.schema.metadata or {}).get(_META, b"{}"))
        return table.to_pandas(), meta
    return pd.read_csv(path, sep="\t"), {}


def coordinates(frame):
    frame = frame.copy()
    frame["chrom"] = frame.chrom.astype(str)
    frame[["start", "end"]] = frame[["start", "end"]].astype("int64")
    return frame


def sorted_table(frame):
    return coordinates(frame).sort_values(COORDS, kind="stable").reset_index(drop=True)


# Fixed-meaning identity columns of delivered tables.
# branch: main, depth_baseline or depth; result_key values other than these name an analysis.
BRANCHES = ("depth_baseline", "depth")

# A split-half pseudoreplicate of a sample (split_half): its sample name is the source sample's name, HALF and 1 or 2.
HALF = "~half"


def half_source(name):
    """The source sample of a split-half pseudoreplicate's sample name (split_half), else None."""
    base, mark, k = str(name).rpartition(HALF)
    return base if mark and base and k in ("1", "2") else None


def identity(params, **dims):
    """Identity columns for one output: branch (+ depth_seed), analysis, then the given dimensions
    (window_bp, tolerance_bp, ...); dimensions given as None are left out."""
    seed, key = params.get("depth_seed"), params.get("result_key") or ""
    cols = {}
    if "depth_seed" in params or key in BRANCHES:  # operators that can run on a depth branch
        cols["branch"] = "depth" if seed is not None else key if key in BRANCHES else "main"
    if seed is not None:
        cols["depth_seed"] = int(seed)
    if key and key not in BRANCHES + ("primary",):
        cols["analysis"] = key
    cols.update({name: value for name, value in dims.items() if value is not None})
    return cols


def balance_scope(clr, obj, weight):
    """Which balancing the named weight column of this matrix is: the file's own weights or weights
    computed in this run, over which chromosomes, with which filter settings (the column's attributes)."""
    with clr.open("r") as h5:
        attrs = dict(h5["bins"][weight].attrs) if weight in h5["bins"] else {}
    settings = ", ".join(f"{k}={attrs[k].item() if hasattr(attrs[k], 'item') else attrs[k]}"
                         for k in ("mad_max", "ignore_diags", "min_nnz", "cis_only") if k in attrs)
    if weight in obj.facts.get("weights", {}):
        scope = "rebalanced by a merge/rebalance step over the chromosomes of this matrix (" + ",".join(clr.chromnames) + ")"
    else:
        scope = "file's own weights, not recomputed (balanced where the file was made)"
    return f"{weight}: {scope}; {settings}"


def with_identity(frame, cols):
    """The identity columns first, each constant over the table."""
    frame = frame.drop(columns=[c for c in cols if c in frame])
    return pd.concat([pd.DataFrame({c: [v] * len(frame) for c, v in cols.items()}, index=frame.index), frame], axis=1)


def finite(series):
    return pd.to_numeric(series, errors="raise").replace([np.inf, -np.inf], np.nan)


# Link columns: which input set (or matrix) a row comes from. In the files they hold no object ids (content_facts
# below says why): null where every row of the table has the one input, else the set's place among the step's inputs
# (left0, right2); the object ids are in provenance and index.json. The delivered TSV leaves them out. Rows are told
# apart by sample, condition and the identity columns.
OBJECT_ID_COLUMNS = ("set_id", "left_set_id", "right_set_id", "measurement_object_before",
                     "measurement_object_after", "source_matrix", "sampled_matrix",
                     "source_matrix_id", "output_matrix_id")


# An object id as the engine makes it: the type's prefix, '-', 12 hex digits of a hash that includes the reuse key of
# the step that made the object.
_OBJECT_ID = re.compile(r"[a-z][a-z0-9]*-[0-9a-f]{12}")
_ABSOLUTE = re.compile(r"/[^\s/][^\n]*")


def _reference(value):
    return isinstance(value, str) and (_ABSOLUTE.fullmatch(value) or _OBJECT_ID.fullmatch(value)) is not None


def content_facts(value):
    """Facts as an operator's files hold them: without object ids and absolute paths. Which objects an output came
    from and where its input files lie are the object record's (identity facts, provenance): an id carries the reuse
    key of the step that made it, and a path the files' location, so either in the bytes would change this output's
    content hash, and every reuse key after it, when only a key format or a directory changed. write_table,
    write_json and merge_replicates' cooler metadata write facts through this; the facts an operator returns keep
    everything. Entries whose value or key is an id or a path, and such list items, are left out. NumPy scalars
    (np.int64, np.bool_, np.float32 ...) are written as the plain number or bool they hold."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: content_facts(v) for k, v in value.items()
                if not _reference(k) and not _reference(v)
                and not (isinstance(v, (list, tuple)) and v and all(_reference(x) for x in v))}
    if isinstance(value, (list, tuple)):
        return [content_facts(v) for v in value if not _reference(v)]
    return value


def _staged(ctx, name):
    """ctx.staging / name, its folders made (name may hold folders: 'result/classes/sample.parquet')."""
    path = ctx.staging / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_table(ctx, name, frame, meta=None, tsv=False):
    path = _staged(ctx, name)
    table = pa.Table.from_pandas(frame.reset_index(drop=True), preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[_META] = json.dumps(content_facts(meta or {}), sort_keys=True, allow_nan=False).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    if tsv:
        frame.drop(columns=[c for c in OBJECT_ID_COLUMNS if c in frame]).to_csv(
            path.with_suffix(".tsv"), sep="\t", index=False, na_rep="NaN", float_format="%.17g")
    return path


def write_json(ctx, name, value):
    path = _staged(ctx, name)
    path.write_text(json.dumps(content_facts(value), sort_keys=True, indent=2, allow_nan=False) + "\n")
    return path


def contact_sum(clr):
    """Total raw contacts of a cooler and where the number came from: the file's metadata
    info['sum'], or, for files written without it, the count column summed in chunks."""
    if 'sum' in clr.info:
        return int(clr.info['sum']), 'metadata'
    with clr.open('r') as h5:
        counts = h5['pixels/count']
        step = 50_000_000
        return sum(int(counts[i:i + step].sum()) for i in range(0, len(counts), step)), 'pixels'


def output(name, path, facts=None, stats=None):
    return StepOutput(files={name: path}, facts={name: facts or {}},
                      stats=stats or {})


def reference(ctx, obj):
    assembly = obj.facts["reference"]["assembly"]
    return ctx.references[assembly]


def gc_track(ctx, obj):
    size = obj.facts["binning"]["bin_size"]
    paths = reference(ctx, obj)["gc"]
    path = paths[size] if size in paths else paths[str(size)]
    frame, _ = read_table(path)
    return in_data_spelling(ctx, obj, coordinates(frame), "GC table")[COORDS + ["GC"]]


def chrom_view(clr):
    return pd.DataFrame([(str(chrom), 0, int(size), str(chrom))
                         for chrom, size in clr.chromsizes.items()],
                        columns=COORDS + ["name"])


def select_window(obj, params, frame):
    value = params.get("window", obj.facts.get("window"))
    if value is None:
        windows = [int(c.removeprefix("log2_insulation_score_")) for c in frame
                   if c.startswith("log2_insulation_score_")]
        value = windows
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("select one insulation window explicitly")
        value = value[0]
    value = int(value)
    if f"log2_insulation_score_{value}" not in frame:
        raise ValueError(f"insulation window {value} is absent")
    return value


def two_conditions(conditions, reference_condition):
    values = set(conditions)
    if len(values) != 2 or reference_condition not in values:
        raise ValueError("expected two conditions including reference_condition")
    return reference_condition, next(c for c in values if c != reference_condition)


def boundary_facts(obj, meta):
    return {name: obj.facts.get(name, meta.get(name))
            for name in ("reference_set", "measured_samples", "excluded_samples", "calling_samples_known")
            if obj.facts.get(name, meta.get(name)) is not None}


def outputs(files, facts=None, stats=None):
    return StepOutput(files=files, facts=facts or {}, stats=stats or {})


def _reference_sizes(ctx, obj):
    """The assembly's chromosome lengths as its reference table spells them; None when none are registered."""
    ref = reference(ctx, obj)
    if "chromsizes" not in ref:
        lengths = ref.get("chromsizes_lengths")
        return pd.Series(lengths, dtype="int64") if lengths else None
    # Registered references include both headered TSV and headerless genome_table.
    sizes = pd.read_csv(ref["chromsizes"], sep="\t", header=None,
                        names=["chrom", "length"], usecols=[0, 1], dtype={"chrom": str})
    return sizes.loc[sizes.chrom.ne("chrom")].set_index("chrom").length.astype("int64")


def data_chroms(obj, frame=None):
    """{name: length} of the chromosomes as the object's matrix spells them (its inherited reference fact); without
    that fact, the names of frame's chrom column with unknown lengths; None when neither is known."""
    chroms = (obj.facts.get("reference") or {}).get("chroms")
    if chroms:
        return {str(c): int(n) for c, n in chroms}
    if frame is not None and "chrom" in frame:
        return {str(c): None for c in pd.unique(frame.chrom.astype(str))}
    return None


def describe(obj):
    """How a message names an input: its type and sample, else its type and object id."""
    sample = obj.facts.get("sample")
    return f"the {obj.type} of {sample}" if sample else f"the {obj.type} {str(obj.object_id)[:12]}"


def reference_spelling(ctx, obj, table_names, what, names=None, frame=None):
    """{reference-table name: the data's spelling} for the chromosome names of one of the assembly's reference tables
    (what: e.g. 'GC table'). The data's names are names ({name: length} or a list), else data_chroms(obj, frame).
    chr9 / 9, chrM / MT meet when the lengths agree (_chromnames; the table's lengths are the assembly's). Raises when
    the data and the table share no name after that, instead of every lookup silently missing ({} when the data's
    names are unknown)."""
    data = (dict(names) if isinstance(names, dict) else {str(c): None for c in names}) if names is not None \
        else data_chroms(obj, frame)
    if not data:
        return {}
    table_names = [c for c in dict.fromkeys(map(str, table_names)) if c != "chrom"]
    sizes = _reference_sizes(ctx, obj)
    mapping = _chromnames.rename(table_names, data, sizes.to_dict() if sizes is not None else None)
    _chromnames.require_shared(list(data), [mapping.get(c, c) for c in table_names], describe(obj),
                               f"the {obj.facts['reference']['assembly']} {what}", twins=False)
    return mapping


def in_data_spelling(ctx, obj, table, what, names=None):
    """A reference table (chrom column) with its chromosomes respelled as obj's data spells them."""
    mapping = reference_spelling(ctx, obj, table.chrom.astype(str).unique(), what, names)
    return table.assign(chrom=table.chrom.astype(str).map(lambda c: mapping.get(c, c))) if mapping else table


def chromsizes(ctx, obj, names=None, frame=None):
    """The assembly's chromosome lengths, indexed as obj's data spells the chromosomes (reference_spelling)."""
    sizes = _reference_sizes(ctx, obj)
    if sizes is None:
        raise KeyError(f"{obj.facts['reference']['assembly']} has no registered chromosome sizes")
    return sizes.rename(index=reference_spelling(ctx, obj, sizes.index, "chromosome sizes table", names, frame))


def chrom_lengths(ctx, obj, frame):
    """The length of each row's chromosome. Raises, naming both spellings, when frame's chromosomes and the
    assembly's share no name, or when a row's chromosome is there only in another, unmatched spelling: such a
    row would get no length and be dropped without a word."""
    sizes = chromsizes(ctx, obj, frame=frame)
    _chromnames.require_shared(pd.unique(frame.chrom.astype(str)), sizes.index, describe(obj),
                               f"the {obj.facts['reference']['assembly']} chromosome sizes table")
    return frame.chrom.astype(str).map(sizes)


def require_shared_chroms(left, right, left_what, right_what):
    """Two interval tables about to be intersected must share a chromosome name; otherwise every overlap is 0 because
    of how the chromosomes are spelled (e.g. a BED in chr9 against a matrix in 9)."""
    if len(left) and len(right):
        _chromnames.require_shared(pd.unique(left.chrom.astype(str)), pd.unique(right.chrom.astype(str)),
                                   left_what, right_what, twins=False)


def on_analysed(frame, chroms, what, columns=('chrom',)):
    """frame's rows on the analysed chromosomes (every row when chroms is empty). Raises, naming both spellings, when
    frame has rows but none is on them: the set spells its chromosomes otherwise (a spelling the alias rule does not
    know) or covers other chromosomes, and computing on an empty set would report no features as a result."""
    if not chroms:
        return frame
    chroms = [str(c) for c in chroms]
    keep = np.ones(len(frame), bool)
    for c in columns:
        keep &= frame[c].astype(str).isin(chroms).to_numpy()
    kept = frame.loc[keep]
    if len(frame) and not len(kept):
        names = pd.unique(pd.concat([frame[c].astype(str) for c in columns]))
        raise ValueError(f"{what} has {len(frame)} rows on chromosomes {_chromnames.show(names)} and none on the "
                         f"analysed chromosomes {_chromnames.show(chroms)}: check how the set spells its chromosomes "
                         "(e.g. chr9 / 9) and which chromosomes it covers")
    return kept


def evaluable_bins(ctx, obj, frame, window, support_fraction):
    """Insulation bins whose score can be compared: finite, centre not bad, enough valid
    pixels (support_fraction of the (window//bin)^2-1 possible) and window inside the chromosome."""
    bin_size = int((frame.end - frame.start).iloc[0])
    support = frame[f"n_valid_pixels_{window}"].to_numpy(float)
    ends = chrom_lengths(ctx, obj, frame).to_numpy(float)
    return (np.isfinite(frame[f"log2_insulation_score_{window}"].to_numpy(float))
            & ~frame.is_bad_bin.to_numpy(bool)
            & (support >= support_fraction * ((window // bin_size) ** 2 - 1))
            & (frame.start.to_numpy() >= window)
            & (frame.end.to_numpy() + window <= ends))


def gene_id_namespace(objs, given):
    """The gene ID namespace that joins gene annotations, tested genes and processed DE: the caller's value when given
    (each set must then declare the same), else the one value every set declares in the registry. Undeclared or
    differing namespaces stop here, naming each set's declaration (custard pilot 11-16: every set declared the same
    namespace, yet the run stopped asking the caller for it)."""
    if given:
        return given, False
    declared = {str(o.facts.get('source') or o.object_id): o.facts.get('gene_id_namespace') for o in objs}
    values = set(declared.values())
    if len(values) == 1 and None not in values:
        return values.pop(), True
    raise ValueError('gene annotations, tested genes and processed DE need one gene ID namespace: declare the same '
                     'gene_id_namespace on each set in the registry, or give gene_id_namespace; declared: '
                     + ', '.join(f'{k}={v}' for k, v in declared.items()))

"""Measure fixed loops, boundary tracks, or domains without calling features."""
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import cached_property, lru_cache, partial
import hashlib
from itertools import chain
import json
from mmap import mmap
from multiprocessing import get_context
from types import SimpleNamespace
import warnings

import cooler
import cooltools
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cooltools.api.snipping import ObsExpSnipper, _pileup, expand_align_features
from cooltools.lib.checks import is_cooler_balanced
from cooltools.lib.common import assign_view_auto

from ._common import COORDS, evaluable_bins, identity, one, outputs, read_table, with_identity, write_table
from ._columns import column_of
from . import _chromnames, loop_backgrounds as lb
from .tad_strength import reference_domains
from .overview_science import BEDPE, diagonal_mask, safe, view_for


def pileup_balance_scope(clr, obj, weight):
    """Which balancing the named weight column of this matrix is: the file's own weights or weights
    computed in this run, over which chromosomes, with which filter settings (the column's attributes)."""
    with clr.open("r") as h5:
        attrs = dict(h5["bins"][weight].attrs) if weight in h5["bins"] else {}
    settings = ", ".join(f"{k}={attrs[k].item() if hasattr(attrs[k], 'item') else attrs[k]}"
                         for k in ("mad_max", "ignore_diags", "min_nnz", "cis_only") if k in attrs)
    facts = obj.facts
    sample = facts.get("sample")
    label = f"{sample} {weight}" if sample else weight
    if weight in facts.get("balance_status", {}):
        regions = []
        for status in facts["balance_status"][weight]:
            outcome = "converged" if status["converged"] else "not converged"
            count = status["n_iterations"]
            unit = "iteration" if count == 1 else "iterations"
            regions.append(f"{outcome} on {status['chrom']} after {count} {unit}")
        scope = "recomputed, " + ", ".join(regions)
    elif facts.get("balance_parameters") and weight in facts.get("weights", {}):
        converged = facts["weights"][weight].get("converged")
        if converged is None:
            scope = "recomputed, convergence unrecorded"
        elif np.all(converged):
            scope = "recomputed, converged (iteration count unrecorded)"
        else:
            count = facts["balance_parameters"].get("max_iters")
            scope = f"recomputed, not converged (iteration limit {count})"
    else:
        scope = "file-supplied weights"
    return f"{label}: {scope}; {settings}"


# From the core set's fixed_anchor_pileup.py (the retired fixed_anchor_pileup verb), unchanged.
def common_support(stacks, center_window, eligibility):
    """A complete center/window qualifies a loop; every pixel shares support."""
    finite = np.isfinite(stacks).all(axis=0)
    middle = finite.shape[-1] // 2
    half = center_window // 2
    center = slice(middle - half, middle + half + 1)
    region = finite if eligibility == "window" else finite[:, center, center]
    keep = region.all(axis=(1, 2))
    return keep, finite & keep[:, None, None], center


def min_diag_of(clr, params):
    """The near-diagonal lines the pileup masks: as given, else the ignore_diags the balancing weight recorded (the
    diagonals the balancing left out, as the original loop-pileup-diff read it), else 2 (cooltools pileup default)."""
    return diagonal_mask(clr, params["weight"], params.get("min_diag"))[0]


# Keep direct cooltools calls single-process. Its 0.7.0 pool_decorator starts
# a new pool per call, which costs more than snipping one batch (E2 11-20: K5
# 60 s at 1 core, 720 s at 6). The shared O/E snipper uses a step-scoped pool.
SNIP_NPROC = 1


def balanced_cis_total(clr, chroms, weight):
    """The sample's total balanced cis contacts: the finite balanced pixels (the stored upper triangle, diagonal included)
    of every analysed chromosome's cis block, summed. The denominator of the equal-total scaling (scaled_total)."""
    total = 0.0
    for chrom in chroms:
        pixels = clr.matrix(balance=weight, as_pixels=True, join=False).fetch(chrom)
        value = pixels["balanced"].to_numpy(dtype=float)
        total += float(value[np.isfinite(value)].sum())
    return total


def aliased_view_and_expected(view, expected):
    # 0.7.0 interprets a two-character view name as a pair of regions.
    # Alias view names only; keep the original chromosome axes and coordinates.
    view = view.copy()
    aliases = {str(name): f"region_{i}" for i, name in enumerate(view.name)}
    view["name"] = view.name.astype(str).map(aliases)
    expected = expected.copy()
    for col in ("region1", "region2"):
        expected[col] = expected[col].astype(str).map(aliases)
    return view, expected


def snip(clr, anchors, expected, view, params, factor, nproc=SNIP_NPROC):
    """Per-batch cooltools path used as the reference for cached snipping."""
    view, expected = aliased_view_and_expected(view, expected)
    expected[params["expected_value_col"]] /= factor
    stack = cooltools.pileup(
        clr, anchors, view_df=view, expected_df=expected,
        flank=params["flank"], min_diag=min_diag_of(clr, params),
        clr_weight_name=params["weight"], expected_value_col=params["expected_value_col"],
        nproc=nproc)
    # expected was divided by factor; divide observed by the same factor.
    return np.asarray(stack, dtype=float) / factor


class TiledMatrix:
    """Region-relative matrix slices backed by small, overlapping Cooler queries."""

    TILE_BINS = 1024

    def __init__(self, rows, cols, tile, halo):
        self.rows, self.cols = rows, cols
        self.shape = (rows[1] - rows[0], cols[1] - cols[0])
        self.tile = tile
        self.halo = halo

    def tocsr(self):
        # ObsExpSnipper requests CSR on selection. Materialize CSR only for a tile.
        return self

    def __getitem__(self, index):
        row, col = index
        side = self.TILE_BINS
        row_start = row.start // side * side
        col_start = col.start // side * side
        r0 = self.rows[0] + row_start
        c0 = self.cols[0] + col_start
        r1 = min(r0 + side + self.halo, self.rows[1])
        c1 = min(c0 + side + self.halo, self.cols[1])
        return self.tile(r0, r1, c0, c1)[row.start - row_start:row.stop - row_start,
                                       col.start - col_start:col.stop - col_start]


class TiledCooler(cooler.Cooler):
    """Supply the cooltools loop snipper with bounded sparse slices."""

    def __init__(self, clr, flank, weight):
        super().__init__(clr.uri)
        self.halo = 2 * (flank // self.binsize)
        selector = super().matrix(balance=weight, sparse=True)

        # One cache for this map, shared by every selected view region.
        @lru_cache(maxsize=32)
        def tile(r0, r1, c0, c1):
            return selector[r0:r1, c0:c1].tocsr()

        self.tile = tile

    def fetch(self, region1, region2):
        return TiledMatrix(self.extent(region1), self.extent(region2), self.tile, self.halo)

    def matrix(self, **options):
        # The private Cooler passed to ObsExpSnipper serves only its sparse, balanced fetch.
        return SimpleNamespace(fetch=self.fetch)


SNIPPING = ("oe_tiles", "cooltools")


class BatchSnipper:
    """Reuse the selected O/E regions for one map across feature and control batches.

    snipping="cooltools" calls ObsExpSnipper.snip once per window. snipping="oe_tiles" (tiled maps only) applies the
    same per-pixel operations of ObsExpSnipper.snip (balanced pixel, NaN for the weight's masked rows and columns and
    for diagonals below min_diag, divided by the expected of the pixel's diagonal) once to a whole tile, and cuts every
    window of the batch out of that O/E tile. No value is summed or reordered, so the stacks are identical."""

    OE_TILES = 16   # dense O/E tiles kept per map across batches (about 9 MB each at 1024 + halo bins)

    def __init__(self, clr, expected, view, params, *, tiled=False):
        self.clr = clr
        self.tiled = tiled
        self.view, self.expected = aliased_view_and_expected(view, expected)
        self.params = params
        self.selected = {}
        snipping = params.get("snipping") or "oe_tiles"
        if snipping not in SNIPPING:
            raise ValueError(f"snipping must be one of {', '.join(SNIPPING)}, not {snipping!r}")
        self.oe_tiles = tiled and snipping == "oe_tiles"
        self.tiles = OrderedDict()

    @cached_property
    def snipper(self):
        weight = self.params["weight"]
        min_diag = min_diag_of(self.clr, self.params)
        if weight in (None, False):
            min_diag = 2
        else:
            try:
                is_cooler_balanced(self.clr, weight, raise_errors=True)
            except Exception as exc:
                raise ValueError(f"provided cooler is not balanced or {weight} is missing") from exc
        clr = TiledCooler(self.clr, self.params["flank"], weight) if self.tiled else self.clr
        return ObsExpSnipper(clr, self.expected, view_df=self.view, cooler_opts={"balance": weight},
                             min_diag=min_diag, expected_value_col=self.params["expected_value_col"])

    def select(self, region1, region2):
        key = (region1, region2)
        if key not in self.selected:
            # select also sets the expected and weight masks used by snip. Keep that state with its matrix.
            snipper = copy(self.snipper)
            snipper.offsets = {}
            snipper.diag_indicators = {}
            self.selected[key] = snipper, snipper.select(region1, region2)
        return self.selected[key]

    @staticmethod
    def snip(selected, region1, region2, window, trim=0):
        snipper, matrix = selected
        if trim:
            # ObsExpSnipper masks the whole window if its original flank crosses
            # the view boundary. Preserve that mask before shrinking the window.
            s1, e1, s2, e2 = window
            size = snipper.binsize
            lo1, lo2 = snipper.offsets[region1], snipper.offsets[region2]
            if (s1 // size < lo1 or e1 // size > lo1 + matrix.shape[0]
                    or s2 // size < lo2 or e2 // size > lo2 + matrix.shape[1]):
                return snipper.snip(matrix, region1, region2, window)[trim:-trim, trim:-trim]
            bp = trim * size
            window = (s1 + bp, e1 - bp, s2 + bp, e2 - bp)
        return snipper.snip(matrix, region1, region2, window)

    def __call__(self, anchors, trim=0):
        # The cooltools 0.7.0 pileup pipeline, with a selector that lives across batches.
        # _pileup only uses lo/hi for unassigned windows. ObsExpSnipper uses the bp coordinates and its own offsets.
        kind = "bed" if "chrom" in anchors else "bedpe"
        features = assign_view_auto(anchors, self.view)
        features = expand_align_features(features, self.params["flank"], self.clr.binsize, format=kind)
        if trim:
            # The unassigned branch of _pileup uses the bin spans to size its NaN windows.
            features[["lo1", "lo2"]] += trim
            features[["hi1", "hi2"]] -= trim
        _ = self.snipper  # Validate the cooler and expected even when a whole batch is outside the view.
        if self.oe_tiles:
            stack = self.tile_pileup(features, trim)
        else:
            stack = _pileup(features, self.select, partial(self.snip, trim=trim))
        if kind == "bed":
            stack = np.fmax(stack, np.transpose(stack, axes=(0, 2, 1)))
        return np.asarray(stack, dtype=float) / 1.

    def oe_tile(self, region, selected, r0, c0):
        """ObsExpSnipper.snip's per-pixel steps on the tile TiledMatrix serves for windows starting in tile (r0, c0)."""
        key = (region, r0, c0)
        if key in self.tiles:
            self.tiles.move_to_end(key)
            return self.tiles[key]
        snipper, matrix = selected
        side = TiledMatrix.TILE_BINS
        r1 = min(r0 + side + matrix.halo, matrix.shape[0])
        c1 = min(c0 + side + matrix.halo, matrix.shape[1])
        # the same cached CSR tile TiledMatrix.__getitem__ slices for a window in this tile
        tile = matrix.tile(matrix.rows[0] + r0, matrix.rows[0] + r1, matrix.cols[0] + c0, matrix.cols[0] + c1)
        snippet = tile.toarray().astype("float")
        snippet[snipper._isnan1[r0:r1], :] = np.nan
        snippet[:, snipper._isnan2[c0:c1]] = np.nan
        expected = snipper._expected[r0:r1, c0:c1]
        if snipper.min_diag is not None:
            snippet[snipper.diag_indicators[region][r0:r1, c0:c1] < snipper.min_diag] = np.nan
        oe = snippet / expected
        self.tiles[key] = oe
        if len(self.tiles) > self.OE_TILES:
            self.tiles.popitem(last=False)
        return oe

    def tile_pileup(self, features, trim):
        """_pileup with ObsExpSnipper.snip, from per-tile O/E: same windows, masks, values and order."""
        if features["region"].isnull().any():
            warnings.warn("Some features do not have view regions assigned! Some snips will be empty.")
        if "start" in features:
            s1, e1 = features["start"].to_numpy(), features["end"].to_numpy()
            s2, e2 = s1, e1
            lo, hi = features["lo"].to_numpy(), features["hi"].to_numpy()
            shape = (len(features), int(hi[0] - lo[0]) if len(lo) else 0, int(hi[0] - lo[0]) if len(lo) else 0)
        else:
            s1, e1 = features["start1"].to_numpy(), features["end1"].to_numpy()
            s2, e2 = features["start2"].to_numpy(), features["end2"].to_numpy()
            lo1, hi1 = features["lo1"].to_numpy(), features["hi1"].to_numpy()
            lo2, hi2 = features["lo2"].to_numpy(), features["hi2"].to_numpy()
            shape = (len(features), int(hi1[0] - lo1[0]) if len(lo1) else 0, int(hi2[0] - lo2[0]) if len(lo2) else 0)
        # Windows of unassigned features are empty, as _extract_stack gives them.
        stack = np.full(shape, np.nan)
        side = TiledMatrix.TILE_BINS
        size = self.clr.binsize
        regions = features["region"].fillna("").to_numpy()
        for region in pd.unique(regions):
            if region == "":
                continue
            rows = np.flatnonzero(regions == region)
            selected = self.select(region, region)
            snipper, matrix = selected
            offset = snipper.offsets[region]
            # ObsExpSnipper.snip: region-relative bins of the window; out of the region -> all NaN
            a1, b1 = s1[rows] // size - offset, e1[rows] // size - offset
            a2, b2 = s2[rows] // size - offset, e2[rows] // size - offset
            assert (b1 >= 0).all() and (b2 >= 0).all()
            m, n = matrix.shape
            inside = (a1 >= 0) & (a2 >= 0) & (b1 <= m) & (b2 <= n)
            # BatchSnipper.snip with trim: the full window decides the mask, then the window shrinks by trim
            a1, b1, a2, b2 = a1 + trim, b1 - trim, a2 + trim, b2 - trim
            h, w = int(b1[0] - a1[0]), int(b2[0] - a2[0])
            if h != shape[1] or w != shape[2]:
                raise AssertionError("Pileup accepts only windows of the same size")
            rows, a1, a2 = rows[inside], a1[inside], a2[inside]
            t1, t2 = a1 // side * side, a2 // side * side
            tiles = pd.DataFrame(dict(t1=t1, t2=t2)).groupby(["t1", "t2"], sort=False).indices
            for (r0, c0), at in tiles.items():
                windows = np.lib.stride_tricks.sliding_window_view(self.oe_tile(region, selected, int(r0), int(c0)), (h, w))
                stack[rows[at]] = windows[a1[at] - r0, a2[at] - c0]
        return stack


def _snip_worker(connection, inherited, snippers, buffer):
    # Close the parent's pipe ends after fork so EOF also shuts down idle workers.
    for pipe in inherited:
        pipe.close()
    with connection:
        while True:
            try:
                frame, shape, trim, shards = connection.recv()
            except EOFError:
                return
            stack = np.ndarray(shape, dtype=float, buffer=buffer)
            try:
                for maps, rows in shards:
                    batch = frame.iloc[rows]
                    for i in maps:
                        stack[i, rows] = snippers[i](batch, trim=trim)
            except Exception as exc:
                connection.send(exc)
                return
            connection.send(None)


@contextmanager
def batch_snippers(clrs, tables, views, params, chroms, nproc, *, tiled=False):
    """Snip chromosome × map shards in one pool and restore the original batch order."""
    snippers = [BatchSnipper(clr, table, view, params, tiled=tiled)
                for clr, table, view in zip(clrs, tables, views)]
    n_maps = len(snippers)
    n_workers = min(nproc, n_maps * len(chroms))
    if n_workers <= 1:
        try:
            yield lambda frame, trim=0: np.stack([snip(frame, trim=trim) for snip in snippers])
        finally:
            snippers.clear()
        return

    # Keep each map on the same worker across batches. If there are more cores
    # than maps, give each map its own group of workers and split its chromosomes.
    if n_maps >= n_workers:
        groups = [(i, tuple(range(i, n_maps, n_workers))) for i in range(n_workers)]
        lanes = dict.fromkeys(chroms, groups)
    else:
        boundaries = [i * n_workers // n_maps for i in range(n_maps + 1)]
        lanes = {chrom: [(lo + j % (hi - lo), (i,))
                         for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:]))]
                 for j, chrom in enumerate(chroms)}
    width = 2 * (params["flank"] // clrs[0].binsize) + 1
    # One batch buffer for the whole step. Workers write disjoint slots and the
    # reducer reads after all replies. No dense windows travel down the pipes.
    size = n_maps * params["batch_size"] * width ** 2 * np.dtype(float).itemsize
    # Fork makes the read-only inputs and the anonymous buffer available
    # without serialization. Cooler handles are opened and closed within reads.
    ctx = get_context("fork")
    with mmap(-1, size) as buffer, ExitStack() as cleanup:
        pipes = []
        # Close all pipes before joining any worker, including on a snip failure.
        with ExitStack() as connections:
            for _ in range(n_workers):
                parent, child = ctx.Pipe()
                pipes.append(connections.enter_context(parent))
                with child:
                    proc = ctx.Process(target=_snip_worker, args=(child, pipes, snippers, buffer))
                    proc.start()
                cleanup.callback(proc.close)
                cleanup.callback(proc.join)

            def snip_batch(frame, trim=0):
                chrom_col = "chrom" if "chrom" in frame else "chrom1"
                groups = frame.groupby(chrom_col, sort=False, observed=True).indices
                tasks = [[] for _ in pipes]
                for chrom, rows in groups.items():
                    rows = slice(None) if len(rows) == len(frame) else rows
                    for worker, maps in lanes[chrom]:
                        tasks[worker].append((maps, rows))
                side = width - 2 * trim
                shape = (n_maps, len(frame), side, side)
                active = [(pipe, shards) for pipe, shards in zip(pipes, tasks) if shards]
                for pipe, shards in active:
                    pipe.send((frame, shape, trim, shards))
                for pipe, _ in active:
                    if (error := pipe.recv()) is not None:
                        raise error
                return np.ndarray(shape, dtype=float, buffer=buffer)

            yield snip_batch


def shifted_batches(anchors, params):
    """Yield the original repetition-major controls without copying the whole anchor table."""
    total = len(anchors) * params["shift_controls"]
    batch_size = params["batch_size"]
    distances = np.random.RandomState(params["shift_seed"])
    signs = np.random.RandomState(params["shift_seed"])
    low, high = params["min_shift"], params["max_shift"]
    # The old draw generated all distances before any signs. Advance a
    # second generator to the end of those distance draws first.
    for start in range(0, total, batch_size):
        signs.randint(low, high, min(batch_size, total - start))
    for start in range(0, total, batch_size):
        owner = np.arange(start, min(start + batch_size, total)) % len(anchors)
        shift = distances.randint(low, high, len(owner)) * signs.choice([-1, 1], len(owner))
        batch = anchors.iloc[owner][BEDPE].reset_index(drop=True)
        batch[["start1", "end1", "start2", "end2"]] += shift[:, None]
        yield batch, owner


def read_loop_source(reference, motif_class, labels_path):
    """Read only the coordinates and any lineage needed by the loop delivery."""
    if reference.suffix == ".parquet":
        names = pq.read_schema(reference).names
        columns = BEDPE + LOOP_PAIR_LINEAGE if set(LOOP_PAIR_LINEAGE) <= set(names) else BEDPE
        source = pd.read_parquet(reference, columns=columns)
    else:
        source = read_table(reference)[0]
    if motif_class:
        columns = BEDPE + ["motif_class"]
        labels = (pd.read_parquet(labels_path, columns=columns) if labels_path.suffix == ".parquet"
                  else read_table(labels_path)[0])
        classes = ("tandem_forward", "tandem_reverse") if motif_class == "tandem" else (motif_class,)
        keep = labels.loc[labels.motif_class.isin(classes), BEDPE].drop_duplicates()
        source = source.merge(keep, how="inner", on=BEDPE, sort=False, validate="many_to_one")
    return source


def write_loop_batches(ctx, path, chunks, columns, ident, facts, samples):
    """Use sample metadata to establish the schema even if the first sample lacks a replicate."""
    first = next(chunks, None)
    if first is None:
        return write_table(ctx, path, with_identity(pd.DataFrame(columns=columns), ident), facts, tsv=True)
    schema_frame = first.iloc[:1].loc[first.index[:1].repeat(len(samples))].copy()
    for field in ("sample", "condition", "replicate"):
        schema_frame[field] = [s.facts.get(field) for s in samples]
    chunks = (with_identity(frame, ident) for frame in chain((first,), chunks))
    return write_table(ctx, path, with_identity(schema_frame, ident), facts, tsv=True, batches=chunks)


def observed_snip(clr, anchors, view, params, flank, nproc=SNIP_NPROC):
    """Balanced observed windows (no expected), as Juicer APA aggregates them (KR there, the balancing column here)."""
    view = view.copy()
    view["name"] = [f"region_{i}" for i in range(len(view))]
    stack = cooltools.pileup(clr, anchors, view_df=view, flank=flank, min_diag=min_diag_of(clr, params),
                             clr_weight_name=params["weight"], nproc=nproc)
    return np.asarray(stack, dtype=float)


def edge_flags(clr, anchors, flank):
    flags = np.zeros(len(anchors), dtype=bool)
    for side in (1, 2):
        center = ((anchors[f"start{side}"] + anchors[f"end{side}"]) // 2
                  // clr.binsize * clr.binsize)
        sizes = anchors[f"chrom{side}"].map(clr.chromsizes)
        # A partial terminal bin belongs to the matrix and is not truncation.
        n_bins = (sizes + clr.binsize - 1) // clr.binsize
        flags |= ((center - flank < 0) | (center + flank >= n_bins * clr.binsize)).to_numpy()
    return flags


def feature_ids(frame):
    """Coordinate identities survive input reordering and scope changes."""
    return [hashlib.sha256("\t".join(map(str, row)).encode()).hexdigest()[:24]
            for row in frame[BEDPE].itertuples(index=False, name=None)]


# set_id: null in the files; every row of a table comes from the one reference set, which the object record names
# (provenance inputs); an object id here would carry the upstream reuse key into this output's content hash
LOOP_PAIR_LINEAGE = ["primary_loop_id", "primary_start2", "primary_end2", "distance_bp", "target_rank"]
VALUE_COLUMNS = ["set_id", "feature_id", "sample", "condition", "replicate", "region_id", "common_support_id", "metric", "value", "n_valid", "n_total"]
SUPPORT_COLUMNS = ["set_id", "feature_id", "sample", "condition", "replicate", "region_id", "common_support_id", "eligible", "n_valid", "n_total", "edge_truncated"]
SUMMARY_COLUMNS = ["sample", "condition", "replicate", "metric", "value", "set_id", "n_features", "n_eligible", "n_valid", "n_total", "common_support_id", "chrom", "start", "end", "is", "not_evaluable"]
CELL_COLUMNS = ["set_id", "sample", "offset_x", "offset_y", "value_sum", "n_valid", "value_mean"]


# Parameters each mode does not read (the delivered parameter rows say so instead of showing a value).
PILEUP = ("center_window", "flank", "min_diag", "min_distance", "max_distance", "batch_size", "common_support",
          "shift_controls", "min_shift", "max_shift", "shift_seed")
UNUSED = {"loop": {name: "feature_kind=loop reads no insulation track" for name in ("window", "support_fraction")},
          "boundary": {**{name: "feature_kind=boundary reads only the insulation track and does no pileup" for name in PILEUP},
                       **{name: "feature_kind=boundary reads only the insulation track, not the matrix" for name in ("view", "chroms", "weight", "expected_value_col")}},
          "domain": {**{name: "feature_kind=domain does no pileup and uses the O/E inside domains" for name in PILEUP},
                     **{name: "with feature_kind=domain the view, balancing column and O/E denominator come from the expected table (view, weight_column, balanced.avg)"
                        for name in ("view", "chroms", "weight", "expected_value_col")},
                     **{name: "feature_kind=domain reads no insulation track" for name in ("window", "support_fraction")}}}


SITE_COLUMNS = ["chrom", "start", "end", "sample_a", "condition_a", "sample_b", "condition_b", "n_partners", "n_evaluable",
                "mean_a", "mean_b", "change", "rank", "gap_to_next_lower", "gap_to_next_higher", "rank_in_chrom",
                "gap_in_chrom_to_next_lower", "gap_in_chrom_to_next_higher"]


def site_summary(anchors, centre, matrices):
    """Per-site summary of the pairs (site_summary): each anchor interval is a site, its partners the pairs it is in.
    A pair is evaluable when its centre O/E is finite in every sample (the common centre support), so every sample
    reads a site over the same partners. For each two samples a, b (in input order) and each site: mean_a, mean_b =
    the equal-weight mean of the centre O/E over the site's evaluable partners, change = mean_b - mean_a (= the mean of
    the per-pair change b - a over those partners). Sites are ranked by change, descending (1 = largest gain from a
    to b, the last = largest loss), over all sites and within each chromosome, with the gap to the next lower and the
    next higher site, so a near tie is visible. coolpup.py --by_window (Flyamer 2020) aggregates the pairs of each
    window the same way but pools their pileup; here the per-pair centre O/E is averaged."""
    evaluable = np.isfinite(centre).all(axis=0)
    ends = pd.concat([pd.DataFrame({"chrom": anchors[f"chrom{i}"].to_numpy(), "start": anchors[f"start{i}"].to_numpy(),
                                    "end": anchors[f"end{i}"].to_numpy(), "pair": np.arange(len(anchors))})
                      for i in (1, 2)], ignore_index=True)
    ends["evaluable"] = evaluable[ends.pair.to_numpy()]
    keys = ["chrom", "start", "end"]
    sites = ends.groupby(keys, sort=True).agg(n_partners=("pair", "size"), n_evaluable=("evaluable", "sum")).reset_index()
    means = []
    for i in range(len(matrices)):
        ends["value"] = np.where(ends.evaluable, centre[i][ends.pair.to_numpy()], np.nan)
        means.append(sites[keys].merge(ends.groupby(keys)["value"].mean().reset_index(), on=keys, how="left")["value"].to_numpy())
    tables = []
    for a in range(len(matrices)):
        for b in range(a + 1, len(matrices)):
            t = sites.assign(sample_a=matrices[a].facts["sample"], condition_a=matrices[a].facts.get("condition"),
                             sample_b=matrices[b].facts["sample"], condition_b=matrices[b].facts.get("condition"),
                             mean_a=means[a], mean_b=means[b], change=means[b] - means[a])
            t = t.sort_values(["change", "chrom", "start", "end"], ascending=[False, True, True, True],
                              na_position="last").reset_index(drop=True)
            ok = t.change.notna()
            for scope, groups in (("", [np.flatnonzero(ok.to_numpy())]),
                                  ("_in_chrom", [g.index.to_numpy() for _, g in t[ok].groupby("chrom", sort=False)])):
                rank = "rank" if not scope else "rank_in_chrom"
                for col in (rank, f"gap{scope}_to_next_lower", f"gap{scope}_to_next_higher"):
                    t[col] = np.nan
                for idx in groups:
                    change = t.change.to_numpy()[idx]
                    t.loc[idx, rank] = np.arange(1, len(idx) + 1)
                    t.loc[idx, f"gap{scope}_to_next_lower"] = change - np.append(change[1:], np.nan)
                    t.loc[idx, f"gap{scope}_to_next_higher"] = np.insert(change[:-1], 0, np.nan) - change
            tables.append(t)
    frame = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=SITE_COLUMNS)
    for col in ("rank", "rank_in_chrom"):
        frame[col] = frame[col].astype("Int64")
    return frame.reindex(columns=SITE_COLUMNS)


def fixed_domains(ctx, reference, view, chromsizes):
    """Select intervals in the sample's view, using its chromosome and region names for lookup."""
    frame = read_table(reference.path)[0][COORDS].astype({"chrom": str})
    source = reference.facts.get("reference") or {}
    lengths = (ctx.references.get(source.get("assembly")) or {}).get("chromsizes_lengths") or {}
    # An imported interval's last start gives a lower bound, so only exact reference lengths constrain aliases.
    if source.get("lengths") == "exact":
        lengths = {**lengths, **dict(source.get("chroms", []))}
    renames = _chromnames.rename(frame.chrom.unique(), chromsizes, lengths)
    if renames:
        frame["chrom"] = frame.chrom.replace(renames)
    if reference.type == "boundary_set":
        return reference_domains(frame, view)
    # Each interval takes the first region that contains it. One crossing a region edge cannot use one expected.
    domains = frame.drop_duplicates() if reference.type == "tad_set" else frame
    domains = domains.reset_index(drop=True)
    domains["region"] = None
    for region in view.itertuples(index=False):
        inside = (domains.chrom.eq(region.chrom) & domains.start.ge(region.start)
                  & domains.end.le(region.end) & domains.region.isna())
        domains.loc[inside, "region"] = region.name
    domains = domains.loc[domains.region.notna()]
    if reference.type == "tad_set":
        domains = domains.sort_values(COORDS, kind="stable")
    return domains.reset_index(drop=True)


def interval_notes(obj, intervals, view):
    """Data notes for a sample with no selected interval, independent of its chromosome spelling."""
    if len(intervals):
        return []
    return [f"Sample {obj.facts['sample']} has no interval within its analysed chromosome regions "
            f"({_chromnames.show(view.chrom) or 'none'})."]


def interval_measurements(ctx, inputs, params):
    kind = params["feature_kind"]
    notes = []
    if kind == "boundary":
        obj, reference = one(inputs, "track"), one(inputs, "boundaries")
        intervals = read_table(reference.path)[0][COORDS].drop_duplicates().reset_index(drop=True)
        track = read_table(obj.path)[0]
        native = track.set_index(COORDS)[f'log2_insulation_score_{params["window"]}']
        where = intervals.set_index(COORDS).index
        measured = native.reindex(where).to_numpy()
        valid = np.isfinite(measured).astype(int)
        # Without support_fraction a finite score is eligible; with it, the call_boundaries evaluable rule.
        eligible = valid if params["support_fraction"] is None else (pd.Series(
            evaluable_bins(ctx, obj, track, params["window"], params["support_fraction"]), index=native.index)
            .reindex(where).fillna(False).to_numpy(bool).astype(int))
        totals = np.ones(len(intervals), dtype=int)
        regions = intervals.chrom
        metric = "is"
        definition = dict(track=obj.object_id, window=params["window"],
                          aggregation="exact chrom/start/end alignment; missing scores remain NaN",
                          eligible=("finite score" if params["support_fraction"] is None else
                                    "call_boundaries evaluable rule at support_fraction"))
    else:
        obj, expected = one(inputs, "matrices"), one(inputs, "expecteds")
        table, settings = read_table(expected.path)
        view = pd.DataFrame(settings["view_regions"], columns=COORDS + ["name"])
        reference = one(inputs, "domains" if inputs["domains"] else "boundaries")
        clr = cooler.Cooler(obj.uri)
        domains = fixed_domains(ctx, reference, view, clr.chromsizes.to_dict())
        snipper = ObsExpSnipper(clr, table, view_df=view,
            cooler_opts={"balance": settings["weight_column"]},
            min_diag=settings["ignore_diags"], expected_value_col="balanced.avg")
        values, counts, potential = {}, {}, {}
        for region, group in domains.groupby("region", sort=False):
            selected = snipper.select(region, region)
            for index, domain in group.iterrows():
                snippet = snipper.snip(selected, region, region,
                    (domain.start, domain.end, domain.start, domain.end))
                finite = snippet[np.isfinite(snippet)]
                values[index] = float(finite.mean()) if len(finite) else np.nan
                counts[index] = len(finite)
                unmasked = max(0, snippet.shape[0] - settings["ignore_diags"])
                potential[index] = unmasked * (unmasked + 1) // 2
        measured = pd.Series(values, dtype=float).reindex(domains.index).to_numpy()
        valid = pd.Series(counts, dtype="int64").reindex(domains.index).to_numpy()
        totals = pd.Series(potential, dtype="int64").reindex(domains.index).to_numpy()
        intervals, regions = domains[COORDS], domains.region
        notes = interval_notes(obj, intervals, view)
        metric = "intra_domain_oe"
        definition = dict(expected=expected.object_id, bin_size=settings["bin_size"],
            view=settings["view"], weight=settings["weight_column"], ignore_diags=settings["ignore_diags"],
            expected_value_col="balanced.avg", smooth=settings["smoothed"],
            domains=("provided domain intervals within expected view regions" if inputs["domains"] else
                     "adjacent reference boundary starts within each expected view region; no terminal domains"),
            aggregation="mean of finite per-domain upper-triangle pixel O/E means; equal domain weight")
    anchors = pd.DataFrame({f"{column}{side}": intervals[column].to_numpy()
                            for side in (1, 2) for column in COORDS})[BEDPE]
    anchors["feature_id"] = feature_ids(anchors)
    sample = obj.facts["sample"]
    base = dict(set_id=None, feature_id=anchors.feature_id, sample=sample,
                condition=obj.facts.get("condition"), replicate=obj.facts.get("replicate"),
                region_id=regions.to_numpy(), common_support_id="")
    values = pd.DataFrame(dict(**base, metric=metric, value=measured, n_valid=valid, n_total=totals))
    # These modes measure each sample independently, just as the original operators did.
    summary = dict(sample=sample, condition=obj.facts.get("condition"), replicate=obj.facts.get("replicate"),
                   metric=metric, set_id=None, common_support_id="", n_features=len(intervals))
    if kind == "boundary":
        summaries = pd.DataFrame(dict(**summary, value=measured, n_eligible=eligible, n_valid=valid, n_total=totals,
                                     **{c: intervals[c].to_numpy() for c in COORDS}, **{"is": measured}))
    else:
        summaries = pd.DataFrame([dict(**summary, value=float(pd.Series(measured).mean()),
            n_eligible=int(np.isfinite(measured).sum()), n_valid=int(valid.sum()), n_total=int(totals.sum()))])
    facts = safe(dict(sample=sample, reference_set=reference.object_id, parameters=params,
                      feature_kind=kind, definition=definition))
    frames = dict(values=values[VALUE_COLUMNS], support=pd.DataFrame(columns=SUPPORT_COLUMNS),
                  summary=summaries.reindex(columns=SUMMARY_COLUMNS), cells=pd.DataFrame(columns=CELL_COLUMNS))
    where = f"result/measure_features/{params['result_key']}_{sample}/"
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity(params, window_bp=int(params["window"]) if kind == "boundary" else None)
    files = {name: write_table(ctx, where + name + ".parquet", with_identity(frame, ident), facts, tsv=True)
             for name, frame in frames.items()}
    write_table(ctx, where + "anchors.parquet", with_identity(anchors, ident), facts, tsv=True)
    settings = {} if kind == "boundary" else {"ObsExpSnipper min_diag": settings["ignore_diags"],
                                             "diagonal mask source": settings.get("diagonal_mask_source", "expected table ignore_diags")}
    return outputs(files, facts={name: facts for name in files},
                   stats={"n_features": len(intervals), "n_samples": 1, "settings": settings,
                          "unused_params": UNUSED[kind], **({"data_notes": notes} if notes else {})})


def run(ctx, inputs, params):
    if params["feature_kind"] != "loop":
        return interval_measurements(ctx, inputs, params)
    matrices = inputs["matrices"]
    reference = one(inputs, "reference_set")
    motif_class = params.get("motif_class") or None
    source = read_loop_source(reference.path, motif_class, one(inputs, "motif_labels").path if motif_class else None)
    anchors = source[BEDPE].copy()
    anchors[["chrom1", "chrom2"]] = anchors[["chrom1", "chrom2"]].astype(str)
    anchors["feature_id"] = feature_ids(anchors)
    lineage = None
    if set(LOOP_PAIR_LINEAGE) <= set(source):
        lineage = anchors.join(source[LOOP_PAIR_LINEAGE])
        anchors = anchors.drop_duplicates("feature_id")
    del source
    clrs = [cooler.Cooler(o.uri) for o in matrices]
    size = clrs[0].binsize
    min_bp, max_bp = params["min_distance"], params["max_distance"]
    distance = ((anchors.start2 + anchors.end2 - anchors.start1 - anchors.end1) / 2).abs()
    cis = anchors.chrom1.eq(anchors.chrom2)
    analysed = anchors.chrom1.isin(params["chroms"] or clrs[0].chromnames)
    if min_bp is None:
        # Juicer APA rounds the midpoint separation to the nearest bin before applying -n.
        mid1 = (anchors.start1 + anchors.end1) // 2
        mid2 = (anchors.start2 + anchors.end2) // 2
        shorter = (((mid2 - mid1).abs() / size).round() < 30)
    else:
        shorter = distance < min_bp
    longer = (distance > max_bp) if max_bp is not None else pd.Series(False, index=anchors.index)
    low_label = "30 bins (rounded midpoint separation)" if min_bp is None else f"{min_bp:,} bp"
    high_label = "no upper limit" if max_bp is None else f"{max_bp:,} bp"
    eligible = cis & analysed
    filtered = dict(what="loops", before=len(anchors), by=[
        dict(rule="on two chromosomes", removed=int((~cis).sum())),
        dict(rule="not on the analysed chromosomes", removed=int((cis & ~analysed).sum())),
        dict(rule="shorter than", removed=int((eligible & shorter).sum()), parameter="min_distance", value=low_label),
        dict(rule="longer than", removed=int((eligible & ~shorter & longer).sum()), parameter="max_distance", value=high_label),
    ])
    anchors = anchors.loc[eligible & ~shorter & ~longer].reset_index(drop=True)
    filtered["after"] = len(anchors)
    expected = {o.facts["source_matrix"]: o for o in inputs["expecteds"]}
    if params["flank"] % size or params["center_window"] % 2 != 1 or not 0 < params["center_window"] <= 2 * (params["flank"] // size) + 1:
        raise ValueError("flank must align to bins and center_window must be odd and fit inside the window")
    views = [view_for(clr, ctx, obj, params) for clr, obj in zip(clrs, matrices)]
    tables = [read_table(expected[o.object_id].path)[0] for o in matrices]
    params = {**params, "expected_value_col": column_of(tables[0].columns, params["expected_value_col"])}
    width = 2 * (params["flank"] // size) + 1
    sums = np.zeros((len(matrices), width, width))
    counts = np.zeros_like(sums, dtype=np.int64)
    total = np.zeros(len(matrices))
    valid_count = np.zeros(len(matrices), dtype=np.int64)
    eligible_count = {}
    # names the support these matrices share on these loops, from what they are (the loops' coordinates, the samples
    # and their depth draws, the rule), not from object ids, which carry upstream reuse keys
    common_id = (hashlib.sha256(json.dumps([sorted(anchors.feature_id), sorted(
                     ([o.facts["sample"], (o.facts.get("sampling") or {}).get("seed")] for o in matrices), key=json.dumps),
                     params["common_support"]]).encode()).hexdigest()[:24]
                 if params["common_support"] != "independent" else "")
    middle, half = width // 2, params["center_window"] // 2
    center = slice(middle - half, middle + half + 1)

    def measured(snip_batch, frame, trim=0):
        """Snip one batch in every matrix and apply the chosen pixel support."""
        stacks = snip_batch(frame[BEDPE], trim=trim)
        box = slice(None) if trim else center
        central = stacks[:, :, box, box]
        finite = np.isfinite(central)
        if params["common_support"] == "independent":
            pixels = np.isfinite(stacks)
            center_support = finite
            keep = finite.any(axis=(2, 3))
        else:
            eligible, joint, _ = common_support(stacks, params["center_window"], params["common_support"])
            pixels = np.broadcast_to(joint, stacks.shape)
            center_support = pixels[:, :, box, box]
            keep = np.broadcast_to(eligible, central.shape[:2])
        numerator = np.where(center_support, central, 0).sum(axis=(2, 3))
        return stacks, pixels, finite, center_support, keep, numerator, center_support.sum(axis=(2, 3))

    backgrounds = set(params.get("backgrounds") or [])
    donut = lb.donut_size(size) if "donut" in backgrounds else None
    if donut and donut[0] > width // 2:
        donut = None   # the kernel does not fit in the pileup window
    shape = (len(matrices), len(anchors))
    donut_values = np.full(shape, np.nan)   # stays NaN without a donut kernel (the summary reads it either way)
    centre_values = np.empty(shape, dtype=float)
    support_keep = np.zeros(len(anchors), dtype=bool)
    # coolpup.py's own enrichment over shifted control (pooled_control_readout): balanced observed (O/E x the expected
    # at the pixel), pooled pixel by pixel over every pair with a finite pixel (sum / count, as PileUpper), the
    # pairs' pileup over the controls' pileup pixel by pixel, the centre center_window^2 averaged (get_enrichment)
    pooled = bool(params.get("pooled_control_readout")) and params["shift_controls"] > 0
    cw = params["center_window"]
    center_valid = np.empty(shape, dtype=np.min_scalar_type(cw ** 2))
    center_finite = np.empty_like(center_valid)
    # equal-total scaled contacts (scaled_total, GENOVA's practice: contacts scaled to one total per sample): the balanced
    # observed centre pixels (O/E x the expected) of the pairs the centre O/E reads, over the sample's balanced cis total
    scaled_total = params.get("scaled_total") if params.get("scaled_contacts", ["enabled"]) else None
    scaled_sum, scaled_n = np.zeros(len(matrices)), np.zeros(len(matrices), dtype=np.int64)
    pooled_sum = {k: np.zeros((len(matrices), cw, cw)) for k in ("pairs", "controls")}
    pooled_n = {k: np.zeros((len(matrices), cw, cw), dtype=np.int64) for k in ("pairs", "controls")}

    def pool(kind, batch, centers):
        for i, (table, view) in enumerate(zip(tables, views)):
            obs = centers[i] * lb.expected_stack(batch, table, view, size, cw, params["expected_value_col"])
            pooled_sum[kind][i] += np.nansum(obs, axis=0)
            pooled_n[kind][i] += np.isfinite(obs).sum(axis=0)

    def parts():
        for start in range(0, len(anchors), params["batch_size"]):
            rows = slice(start, start + params["batch_size"])
            yield rows, anchors.iloc[rows]

    # Shifted control (coolpup.py 1.1.0 _control_regions): each loop is copied n_shifts times and both
    # anchors move by one random shift in [min_shift, max_shift) bp with a random sign, keeping the distance.
    # The copies are measured exactly like the loops; windows leaving the view are empty and unsupported.
    n_shifts = params["shift_controls"]
    control_sum = np.zeros(shape) if n_shifts else None
    control_valid = np.zeros(shape, dtype=np.min_scalar_type(n_shifts * cw ** 2)) if n_shifts else None
    control_eligible = np.zeros(len(matrices), dtype=np.int64)
    with batch_snippers(clrs, tables, views, params, anchors.chrom1.unique(), ctx.nproc, tiled=True) as snip_batch:
        for rows, batch in parts():
            stacks, pixels, finite, center_support, keep, numerators, nvalids = measured(snip_batch, batch)
            with np.errstate(invalid="ignore", divide="ignore"):
                centre_values[:, rows] = numerators / nvalids
            center_valid[:, rows] = nvalids
            center_finite[:, rows] = finite.sum(axis=(2, 3))
            support_keep[rows] = keep.all(axis=0)
            if pooled:
                pool("pairs", batch, stacks[:, :, center, center])
            if scaled_total:
                for i, (table, view) in enumerate(zip(tables, views)):
                    obs = stacks[i][:, center, center] * lb.expected_stack(batch, table, view, size, cw, params["expected_value_col"])
                    used = center_support[i] & np.isfinite(obs)
                    scaled_sum[i] += np.where(used, obs, 0).sum()
                    scaled_n[i] += used.sum()
            if donut:
                for i, (table, view) in enumerate(zip(tables, views)):
                    expected_px = lb.expected_stack(batch, table, view, size, width, params["expected_value_col"])
                    donut_values[i, rows] = lb.donut_oe(stacks[i], expected_px, *donut)
            sums += np.where(pixels, stacks, 0).sum(axis=1)
            counts += pixels.sum(axis=1)
            for i, obj in enumerate(matrices):
                total[i] += numerators[i].sum()
                valid_count[i] += nvalids[i].sum()
                sample = obj.facts["sample"]
                eligible_count[sample] = eligible_count.get(sample, 0) + int(keep[i].sum())
            del stacks, pixels, finite, center_support
        if n_shifts and len(anchors):
            trim = 0 if params["common_support"] == "window" else middle - half
            box = slice(None) if trim else center
            for batch, at in shifted_batches(anchors, params):
                control_stacks, pixels, finite, center_support, keep, numerators, nvalids = measured(snip_batch, batch, trim=trim)
                if pooled:
                    pool("controls", batch, control_stacks[:, :, box, box])
                del control_stacks, pixels, finite, center_support
                for i in range(len(matrices)):
                    np.add.at(control_sum[i], at, numerators[i])
                    np.add.at(control_valid[i], at, nvalids[i])
                    control_eligible[i] += keep[i].sum()

    def identifiers(batch, obj):
        return dict(set_id=None, feature_id=batch.feature_id, sample=obj.facts["sample"], condition=obj.facts["condition"],
                    replicate=obj.facts.get("replicate"), region_id=batch.chrom1, common_support_id=common_id)

    def support_batches():
        for rows, batch in parts():
            for i, (obj, clr) in enumerate(zip(matrices, clrs)):
                yield pd.DataFrame(dict(**identifiers(batch, obj), eligible=center_valid[i, rows] > 0,
                    n_valid=center_finite[i, rows].astype(np.int64), n_total=cw ** 2,
                    edge_truncated=edge_flags(clr, batch, params["flank"])), columns=SUPPORT_COLUMNS)

    def value_batches():
        for rows, batch in parts():
            for i, obj in enumerate(matrices):
                yield pd.DataFrame(dict(**identifiers(batch, obj), metric="center_oe", value=centre_values[i, rows],
                    n_valid=center_valid[i, rows].astype(np.int64), n_total=cw ** 2), columns=VALUE_COLUMNS)
        if n_shifts:
            for i, obj in enumerate(matrices):
                for rows, batch in parts():
                    valid = control_valid[i, rows].astype(np.int64)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        mean = control_sum[i, rows] / valid
                    yield pd.DataFrame(dict(**identifiers(batch, obj), metric="center_oe_shifted_control",
                        value=mean, n_valid=valid, n_total=n_shifts * cw ** 2), columns=VALUE_COLUMNS)
        if donut:
            for i, obj in enumerate(matrices):
                for rows, batch in parts():
                    value = donut_values[i, rows]
                    yield pd.DataFrame(dict(**identifiers(batch, obj), metric="donut_oe", value=value,
                        n_valid=np.isfinite(value).astype(int), n_total=1), columns=VALUE_COLUMNS)
    # APA P2LL (Juicer): balanced observed windows of +-APA_WINDOW bins summed over the loops at least
    # APA_MIN_DISTANCE bins apart, NaN counted 0; one summed matrix per sample
    apa = None
    if "p2ll" in backgrounds:
        apart = ((anchors.start2 + anchors.end2 - anchors.start1 - anchors.end1) / 2 / size).round()
        chosen = anchors.loc[apart.ge(lb.APA_MIN_DISTANCE).to_numpy()].reset_index(drop=True)
        corner = lb.apa_corner(size)
        apa = dict(n=len(chosen), corner=corner, sums=[])
        for clr, view in zip(clrs, views):
            total_apa = np.zeros((2 * lb.APA_WINDOW + 1,) * 2)
            for start in range(0, len(chosen), params["batch_size"]):
                part = chosen.iloc[start:start + params["batch_size"]]
                total_apa += np.nan_to_num(observed_snip(clr, part[BEDPE], view, params, lb.APA_WINDOW * size),
                                                         nan=0.0).sum(axis=0)
            apa["sums"].append(total_apa)
    summary, cells = [], []
    yy, xx = np.mgrid[-width // 2 + 1:width // 2 + 1, -width // 2 + 1:width // 2 + 1]
    for i, obj in enumerate(matrices):
        sample = obj.facts["sample"]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = sums[i] / counts[i]
        # With complete center support, pixel and equal-loop means coincide.
        summary.append(dict(sample=sample, condition=obj.facts["condition"], replicate=obj.facts.get("replicate"),
                            metric="center_oe", value=total[i] / valid_count[i] if valid_count[i] else np.nan,
                            set_id=None, n_features=len(anchors), n_eligible=eligible_count.get(sample, 0),
                            n_valid=int(valid_count[i]), n_total=len(anchors) * params["center_window"] ** 2,
                            common_support_id=common_id))
        centre_row = summary[-1]
        if n_shifts:
            observed = summary[-1]["value"]
            control = control_sum[i].sum() / control_valid[i].sum() if control_valid[i].sum() else np.nan
            shared = dict(sample=sample, condition=obj.facts["condition"], replicate=obj.facts.get("replicate"),
                          set_id=None, n_features=len(anchors), n_eligible=int(control_eligible[i]),
                          n_valid=int(control_valid[i].sum()), n_total=len(anchors) * n_shifts * params["center_window"] ** 2,
                          common_support_id=common_id)
            summary.append(dict(shared, metric="center_oe_shifted_control", value=control))
            summary.append(dict(shared, metric="center_oe_over_shifted_control", value=observed / control))
            if pooled:
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio = (pooled_sum["pairs"][i] / pooled_n["pairs"][i]) / (pooled_sum["controls"][i] / pooled_n["controls"][i])
                summary.append(dict(shared, metric="pooled_observed_over_shifted_control",
                                    value=float(np.nanmean(ratio)) if np.isfinite(ratio).any() else np.nan,
                                    common_support_id="", n_eligible=len(anchors), n_valid=int(pooled_n["pairs"][i].sum()),
                                    n_total=len(anchors) * cw ** 2))
        if scaled_total:
            whole = balanced_cis_total(clrs[i], params["chroms"] or clrs[i].chromnames, params["weight"])
            with np.errstate(invalid="ignore", divide="ignore"):
                scaled = scaled_sum[i] / scaled_n[i] * scaled_total / whole if scaled_n[i] and whole > 0 else np.nan
            same = {k: v for k, v in centre_row.items() if k not in ("metric", "value")}
            summary.append(dict(same, metric="scaled_contacts", value=scaled, n_valid=int(scaled_n[i])))
            summary.append(dict(same, metric="balanced_cis_total", value=whole, n_valid=int(scaled_n[i])))
        base = dict(sample=sample, condition=obj.facts["condition"], replicate=obj.facts.get("replicate"),
                    set_id=None, n_features=len(anchors), common_support_id=common_id)
        if "donut" in backgrounds:
            # the loops whose centre is valid in every sample (center support) and whose donut has a finite pixel in
            # every sample: the centre O/E and the donut O/E averaged over the same loops, then divided
            both = (support_keep & np.isfinite(donut_values).all(axis=0)) if donut else np.zeros(len(anchors), bool)
            centre = centre_values[i][both]
            ring = donut_values[i][both]
            ratio = centre.mean() / ring.mean() if both.any() and ring.mean() > 0 else np.nan
            why = ("" if both.any() else "no donut kernel at this bin size (cooltools recommends none above 28 kb)" if not donut
                   else "no loop with a valid centre and donut in every sample")
            summary.append(dict(base, metric="donut_oe", value=ring.mean() if both.any() else np.nan,
                                n_eligible=int(both.sum()), n_valid=int(both.sum()), n_total=len(anchors)))
            summary.append(dict(base, metric="center_over_donut", value=ratio, n_eligible=int(both.sum()),
                                n_valid=int(both.sum()), n_total=len(anchors), not_evaluable=why))
        if apa is not None:
            value = lb.p2ll(apa["sums"][i], apa["corner"]) if apa["n"] else np.nan
            summary.append(dict(base, metric="apa_p2ll", value=value, n_eligible=apa["n"], n_valid=apa["n"],
                                n_total=len(anchors),
                                not_evaluable="" if apa["n"] else f"no loop at least {lb.APA_MIN_DISTANCE} bins apart"))
        cells.append(pd.DataFrame(dict(set_id=None, sample=sample, offset_x=xx.ravel(), offset_y=yy.ravel(),
                                       value_sum=sums[i].ravel(), n_valid=counts[i].ravel(), value_mean=mean.ravel())))
    facts = safe(dict(reference=matrices[0].facts.get("reference"), binning=matrices[0].facts.get("binning"),
                      reference_set=reference.object_id, measured_samples=[o.facts["sample"] for o in matrices],
                      source_matrices=[o.object_id for o in matrices], parameters=params,
                      common_support_id=common_id, groups={c: [o.facts["sample"] for o in matrices if o.facts["condition"] == c]
                                                         for c in dict.fromkeys(o.facts["condition"] for o in matrices)},
                      statistic="finite center pixel mean" if not common_id else "complete common-center equal-loop mean",
                      depth_operation="none; observed/expected deterministic scaling cancels",
                      shifted_control=dict(n_shifts=n_shifts, min_shift=params["min_shift"], max_shift=params["max_shift"],
                                           seed=params["shift_seed"], method="coolpup.py 1.1.0 random shifted control: both anchors "
                                           "shifted together by one random distance, measured like the loops; ratio = center_oe / control")
                      if n_shifts else None))
    key = f"depth_seed{params['depth_seed']}" if params["depth_seed"] is not None else params["result_key"]
    where = f"result/measure_features/{key}/"
    if motif_class:
        where += f"{motif_class}/"
        if anchors.empty:
            for row in summary:
                row["not_evaluable"] = f"no {motif_class} pairs"
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity(params, motif_class=motif_class)
    frames = dict(summary=pd.DataFrame(summary).reindex(columns=SUMMARY_COLUMNS), cells=pd.concat(cells, ignore_index=True))
    files = {"support": write_loop_batches(ctx, where + "support.parquet", support_batches(), SUPPORT_COLUMNS, ident, facts, matrices)}
    if lineage is not None:
        # One snip per coordinate pair. Reattach each originating loop for the per-pair delivery.
        values = list(value_batches())
        values = pd.concat(values, ignore_index=True) if values else pd.DataFrame(columns=VALUE_COLUMNS)
        frames["values"] = values.merge(lineage, on="feature_id")
    else:
        files["values"] = write_loop_batches(ctx, where + "values.parquet", value_batches(), VALUE_COLUMNS, ident, facts, matrices)
    files.update({name: write_table(ctx, where + name + ".parquet", with_identity(frame, ident), facts, tsv=True)
                  for name, frame in frames.items()})
    write_table(ctx, where + "anchors.parquet", with_identity(anchors, ident), facts, tsv=True)
    if params.get("site_summary"):
        write_table(ctx, where + "sites.parquet", with_identity(site_summary(anchors, centre_values, matrices), ident),
                    facts, tsv=True)
    scopes = "; ".join(dict.fromkeys(pileup_balance_scope(clr, o, params["weight"]) for clr, o in zip(clrs, matrices)))
    return outputs(files, facts={name: facts for name in files},
                   stats={"n_features": len(anchors), "n_samples": len(matrices), "filtered": filtered,
                          "settings": {"balance_scope": scopes, "loop distance range": f"{low_label} to {high_label}",
                              "diagonal mask source": "; ".join(dict.fromkeys(diagonal_mask(clr, params["weight"], params.get("min_diag"))[1] for clr in clrs))},
                          "unused_params": UNUSED["loop"]})

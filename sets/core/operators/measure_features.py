"""Measure fixed loops, boundary tracks, or domains without calling features."""
import hashlib
import json

import cooler
import cooltools
import numpy as np
import pandas as pd

from cooltools.api.snipping import ObsExpSnipper

from ._common import COORDS, balance_scope, evaluable_bins, identity, one, outputs, read_table, with_identity, write_table
from . import loop_backgrounds as lb
from .tad_strength import reference_domains
from .overview_science import BEDPE, diagonal_mask, safe, view_for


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


# Pileups are snipped serially (cooltools.pileup nproc=1), whatever cores the step was given. cooltools 0.7.0 starts a
# new process pool for every pileup call with nproc > 1 (pool_decorator), and the step worker starts pool children
# from a clean interpreter (spawn / forkserver), so each child imports cooltools again; here a step makes one call
# per matrix and batch (13 matrices x loops, shifted controls and P2LL windows), each a fraction of a second of work,
# and the pools cost 10x the serial wall (E2 11-20: K5 60 s at 1 core, 720 s at 6). A pool shared by the step cannot be
# passed either: pool_decorator passes a given map_functor twice (TypeError). The pileup is the same either way.
SNIP_NPROC = 1


def snip(clr, anchors, expected, view, params, factor, nproc=SNIP_NPROC):
    # 0.7.0 interprets a two-character view name as a pair of regions.
    # Alias view names only; keep the original chromosome axes and coordinates.
    view = view.copy()
    aliases = {str(name): f"region_{i}" for i, name in enumerate(view.name)}
    view["name"] = view.name.astype(str).map(aliases)
    expected = expected.copy()
    for col in ("region1", "region2"):
        expected[col] = expected[col].astype(str).map(aliases)
    expected[params["expected_value_col"]] /= factor
    stack = cooltools.pileup(
        clr, anchors, view_df=view, expected_df=expected,
        flank=params["flank"], min_diag=min_diag_of(clr, params),
        clr_weight_name=params["weight"], expected_value_col=params["expected_value_col"],
        nproc=nproc)
    # expected was divided by factor; divide observed by the same factor.
    return np.asarray(stack, dtype=float) / factor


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


def interval_measurements(ctx, inputs, params):
    kind = params["feature_kind"]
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
        if inputs["domains"]:
            reference = one(inputs, "domains")
            domains = read_table(reference.path)[0][COORDS + ["region"]].copy()
        else:
            reference = one(inputs, "boundaries")
            domains = reference_domains(read_table(reference.path)[0], view)
        snipper = ObsExpSnipper(cooler.Cooler(obj.uri), table, view_df=view,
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
                          "unused_params": UNUSED[kind]})


def run(ctx, inputs, params):
    if params["feature_kind"] != "loop":
        return interval_measurements(ctx, inputs, params)
    matrices = inputs["matrices"]
    reference = one(inputs, "reference_set")
    anchors = read_table(reference.path)[0][BEDPE].copy()
    anchors[["chrom1", "chrom2"]] = anchors[["chrom1", "chrom2"]].astype(str)
    anchors["feature_id"] = feature_ids(anchors)
    distance = (anchors.start2 + anchors.end2 - anchors.start1 - anchors.end1) / 2
    cis = anchors.chrom1.eq(anchors.chrom2)
    analysed = anchors.chrom1.isin(params["chroms"] or cooler.Cooler(matrices[0].uri).chromnames)
    shorter, longer = distance < params["min_distance"], distance > params["max_distance"]
    # how many of the given positions each rule removed, in this order (a position is counted under the first rule it
    # fails), so a reply can say 127 -> 7 longer than max_distance -> 120 (R5 11-19 said only "120 candidates")
    filtered = dict(what="loops", before=len(anchors), by=[
        dict(rule=rule, removed=int(hit.sum()), **({"parameter": name, "value": params[name]} if name else {}))
        for rule, name, hit in (("on two chromosomes", None, ~cis), ("not on the analysed chromosomes", "chroms", cis & ~analysed),
                                ("shorter than", "min_distance", cis & analysed & shorter),
                                ("longer than", "max_distance", cis & analysed & longer))])
    anchors = anchors.loc[cis & analysed & distance.between(params["min_distance"], params["max_distance"])].reset_index(drop=True)
    filtered["after"] = len(anchors)
    expected = {o.facts["source_matrix"]: o for o in inputs["expecteds"]}
    clrs = [cooler.Cooler(o.uri) for o in matrices]
    size = clrs[0].binsize
    if params["flank"] % size or params["center_window"] % 2 != 1 or not 0 < params["center_window"] <= 2 * (params["flank"] // size) + 1:
        raise ValueError("flank must align to bins and center_window must be odd and fit inside the window")
    views = [view_for(clr, ctx, obj, params) for clr, obj in zip(clrs, matrices)]
    tables = [read_table(expected[o.object_id].path)[0] for o in matrices]
    width = 2 * (params["flank"] // size) + 1
    sums = np.zeros((len(matrices), width, width))
    counts = np.zeros_like(sums, dtype=np.int64)
    total = np.zeros(len(matrices))
    valid_count = np.zeros(len(matrices), dtype=np.int64)
    support, values = [], []
    # names the support these matrices share on these loops, from what they are (the loops' coordinates, the samples
    # and their depth draws, the rule), not from object ids, which carry upstream reuse keys
    common_id = (hashlib.sha256(json.dumps([sorted(anchors.feature_id), sorted(
                     ([o.facts["sample"], (o.facts.get("sampling") or {}).get("seed")] for o in matrices), key=json.dumps),
                     params["common_support"]]).encode()).hexdigest()[:24]
                 if params["common_support"] != "independent" else "")
    middle, half = width // 2, params["center_window"] // 2
    center = slice(middle - half, middle + half + 1)

    def measured(frame):
        """Snip one batch in every matrix and apply the chosen pixel support."""
        stacks = np.stack([snip(clr, frame[BEDPE], exp, view, params, 1.)
                           for clr, exp, view in zip(clrs, tables, views)])
        central = stacks[:, :, center, center]
        finite = np.isfinite(central)
        if params["common_support"] == "independent":
            pixels = np.isfinite(stacks)
            center_support = finite
            keep = finite.any(axis=(2, 3))
        else:
            eligible, joint, _ = common_support(stacks, params["center_window"], params["common_support"])
            pixels = np.broadcast_to(joint, stacks.shape)
            center_support = pixels[:, :, center, center]
            keep = np.broadcast_to(eligible, central.shape[:2])
        numerator = np.where(center_support, central, 0).sum(axis=(2, 3))
        return stacks, pixels, finite, center_support, keep, numerator, center_support.sum(axis=(2, 3))

    backgrounds = set(params.get("backgrounds") or [])
    donut = lb.donut_size(size) if "donut" in backgrounds else None
    if donut and donut[0] > width // 2:
        donut = None   # the kernel does not fit in the pileup window
    donut_values = np.full((len(matrices), len(anchors)), np.nan)
    centre_values = np.full((len(matrices), len(anchors)), np.nan)
    support_keep = np.zeros(len(anchors), dtype=bool)
    # coolpup.py's own enrichment over shifted control (pooled_control_readout): balanced observed (O/E x the expected
    # at the pixel), pooled pixel by pixel over every pair with a finite pixel (sum / count, as PileUpper), the
    # pairs' pileup over the controls' pileup pixel by pixel, the centre center_window^2 averaged (get_enrichment)
    pooled = bool(params.get("pooled_control_readout")) and params["shift_controls"] > 0
    cw = params["center_window"]
    pooled_sum = {k: np.zeros((len(matrices), cw, cw)) for k in ("pairs", "controls")}
    pooled_n = {k: np.zeros((len(matrices), cw, cw), dtype=np.int64) for k in ("pairs", "controls")}

    def pool(kind, batch, stacks):
        for i, (table, view) in enumerate(zip(tables, views)):
            obs = (stacks[i] * lb.expected_stack(batch, table, view, size, width, params["expected_value_col"]))[:, center, center]
            pooled_sum[kind][i] += np.nansum(obs, axis=0)
            pooled_n[kind][i] += np.isfinite(obs).sum(axis=0)

    for start in range(0, len(anchors), params["batch_size"]):
        batch = anchors.iloc[start:start + params["batch_size"]]
        stacks, pixels, finite, center_support, keep, numerators, nvalids = measured(batch)
        with np.errstate(invalid="ignore", divide="ignore"):
            centre_values[:, start:start + len(batch)] = numerators / nvalids
        support_keep[start:start + len(batch)] = keep.all(axis=0)
        if pooled:
            pool("pairs", batch, stacks)
        if donut:
            for i, (table, view) in enumerate(zip(tables, views)):
                expected_px = lb.expected_stack(batch, table, view, size, width, params["expected_value_col"])
                donut_values[i, start:start + len(batch)] = lb.donut_oe(stacks[i], expected_px, *donut)
        sums += np.where(pixels, stacks, 0).sum(axis=1)
        counts += pixels.sum(axis=1)
        for i, (obj, clr) in enumerate(zip(matrices, clrs)):
            nvalid, numerator = nvalids[i], numerators[i]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = numerator / nvalid
            total[i] += numerator.sum()
            valid_count[i] += nvalid.sum()
            base = dict(set_id=None, feature_id=batch.feature_id,
                        sample=obj.facts["sample"], condition=obj.facts["condition"],
                        replicate=obj.facts.get("replicate"), region_id=batch.chrom1,
                        common_support_id=common_id)
            values.append(pd.DataFrame(dict(**base, metric="center_oe", value=mean, n_valid=nvalid,
                                            n_total=params["center_window"] ** 2)))
            support.append(pd.DataFrame(dict(**base, eligible=keep[i], n_valid=finite[i].sum(axis=(1, 2)),
                                             n_total=params["center_window"] ** 2,
                                             edge_truncated=edge_flags(clr, batch, params["flank"]))))
    # Shifted control (coolpup.py 1.1.0 _control_regions): each loop is copied n_shifts times and both
    # anchors move by one random shift in [min_shift, max_shift) bp with a random sign, keeping the distance.
    # The copies are measured exactly like the loops; windows leaving the view are empty and unsupported.
    n_shifts = params["shift_controls"]
    control_sum = np.zeros((len(matrices), len(anchors)))
    control_valid = np.zeros((len(matrices), len(anchors)), dtype=np.int64)
    control_eligible = np.zeros(len(matrices), dtype=np.int64)
    if n_shifts and len(anchors):
        draw = np.random.RandomState(params["shift_seed"])
        shift = draw.randint(params["min_shift"], params["max_shift"], len(anchors) * n_shifts)
        shift *= draw.choice([-1, 1], len(anchors) * n_shifts)
        shifted = pd.concat([anchors] * n_shifts, ignore_index=True)
        shifted[["start1", "end1", "start2", "end2"]] += shift[:, None]
        owner = np.tile(np.arange(len(anchors)), n_shifts)
        for start in range(0, len(shifted), params["batch_size"]):
            batch = shifted.iloc[start:start + params["batch_size"]]
            control_stacks, _, _, _, keep, numerators, nvalids = measured(batch)
            if pooled:
                pool("controls", batch, control_stacks)
            at = owner[start:start + params["batch_size"]]
            for i in range(len(matrices)):
                np.add.at(control_sum[i], at, numerators[i])
                np.add.at(control_valid[i], at, nvalids[i])
                control_eligible[i] += keep[i].sum()
        for i, obj in enumerate(matrices):
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = control_sum[i] / control_valid[i]
            values.append(pd.DataFrame(dict(set_id=None, feature_id=anchors.feature_id,
                sample=obj.facts["sample"], condition=obj.facts["condition"], replicate=obj.facts.get("replicate"),
                region_id=anchors.chrom1, common_support_id=common_id, metric="center_oe_shifted_control", value=mean,
                n_valid=control_valid[i], n_total=n_shifts * params["center_window"] ** 2)))
    if donut:
        for i, obj in enumerate(matrices):
            values.append(pd.DataFrame(dict(set_id=None, feature_id=anchors.feature_id,
                sample=obj.facts["sample"], condition=obj.facts["condition"], replicate=obj.facts.get("replicate"),
                region_id=anchors.chrom1, common_support_id=common_id, metric="donut_oe", value=donut_values[i],
                n_valid=np.isfinite(donut_values[i]).astype(int), n_total=1)))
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
    value_cols = VALUE_COLUMNS
    support_cols = SUPPORT_COLUMNS
    values = pd.concat(values, ignore_index=True) if values else pd.DataFrame(columns=value_cols)
    support = pd.concat(support, ignore_index=True) if support else pd.DataFrame(columns=support_cols)
    summary, cells = [], []
    yy, xx = np.mgrid[-width // 2 + 1:width // 2 + 1, -width // 2 + 1:width // 2 + 1]
    for i, obj in enumerate(matrices):
        sample = obj.facts["sample"]
        own = support.loc[support["sample"].eq(sample)]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = sums[i] / counts[i]
        # With complete center support, pixel and equal-loop means coincide.
        summary.append(dict(sample=sample, condition=obj.facts["condition"], replicate=obj.facts.get("replicate"),
                            metric="center_oe", value=total[i] / valid_count[i] if valid_count[i] else np.nan,
                            set_id=None, n_features=len(anchors), n_eligible=int(own.eligible.sum()),
                            n_valid=int(valid_count[i]), n_total=len(anchors) * params["center_window"] ** 2,
                            common_support_id=common_id))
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
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    frames = dict(values=values[value_cols], support=support[support_cols], summary=pd.DataFrame(summary).reindex(columns=SUMMARY_COLUMNS),
                  cells=pd.concat(cells, ignore_index=True))
    ident = identity(params)
    files = {name: write_table(ctx, where + name + ".parquet", with_identity(frame, ident), facts, tsv=True)
             for name, frame in frames.items()}
    write_table(ctx, where + "anchors.parquet", with_identity(anchors, ident), facts, tsv=True)
    if params.get("site_summary"):
        write_table(ctx, where + "sites.parquet", with_identity(site_summary(anchors, centre_values, matrices), ident),
                    facts, tsv=True)
    scopes = "; ".join(dict.fromkeys(balance_scope(clr, o, params["weight"]) for clr, o in zip(clrs, matrices)))
    return outputs(files, facts={name: facts for name in files},
                   stats={"n_features": len(anchors), "n_samples": len(matrices), "filtered": filtered, "settings": {"balance_scope": scopes,
                              "diagonal mask source": "; ".join(dict.fromkeys(diagonal_mask(clr, params["weight"], params.get("min_diag"))[1] for clr in clrs))},
                          "unused_params": UNUSED["loop"]})

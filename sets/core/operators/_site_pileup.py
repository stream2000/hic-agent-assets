"""On-diagonal pileups at 1D sites: the site_pileup operator (measure_loops' site mode before the split).

Each site is a 1D interval (peaks, TSS, boundaries). Its window is cooltools.pileup on the 1D feature (the snippet
+-flank around the site's midpoint bin on the diagonal), O/E over each sample's own distance expected, exactly as
the loop mode snips loops. With flip_negative_strand a site on the '-' strand is turned as coolpup.py 1.1.0 turns it
(flip_snip_func: np.rot90(np.flipud(snip)), strand read from the site's strand column), so every site points the same
way. The readout is coolpup.py 1.1.0's insulation strength (lib/numutils.py get_insulation_strength, ignore_central=0,
ignore_diags=2): the mean of the two within-side quadrants over the mean of the two cross quadrants, centre row and
column left out; > 1 = the site separates the contacts on its two sides. It is read on each sample's mean pileup
(the summary, as coolpup.py annotates a local pileup) and on each site's own window (the values)."""

import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._insulation_strength import insulation_strength
from ._common import identity, outputs, read_table, with_identity, write_table
from ._columns import column_of
from .measure_features import (SUMMARY_COLUMNS, SUPPORT_COLUMNS, VALUE_COLUMNS, batch_snippers, edge_flags,
                               feature_ids, pileup_balance_scope)
from .overview_science import diagonal_mask, safe, view_for

SITE_RULES = ("pixel", "independent")


def read_sites(inputs, chroms, sizes):
    frames = [read_table(o.path)[0] for o in inputs["sites"]]
    sites = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["chrom", "start", "end"])
    keep = ["chrom", "start", "end"] + (["strand"] if "strand" in sites else [])
    sites = sites[keep].copy()
    sites["chrom"] = sites.chrom.astype(str)
    sites["chrom"] = sites.chrom.map(lambda c: _chromnames.rename([c], sizes).get(c, c))
    if "strand" not in sites:
        sites["strand"] = "."
    sites["strand"] = sites.strand.fillna(".").astype(str)
    sites[["start", "end"]] = sites[["start", "end"]].astype("int64")
    sites = sites.loc[sites.chrom.isin(chroms)].drop_duplicates().reset_index(drop=True)
    # the BEDPE form of an on-diagonal window (both sides the site), so ids and edge flags are the loop mode's own
    bedpe = pd.DataFrame({"chrom1": sites.chrom, "start1": sites.start, "end1": sites.end,
                          "chrom2": sites.chrom, "start2": sites.start, "end2": sites.end})
    sites["feature_id"] = feature_ids(bedpe)
    return sites, bedpe


def run(ctx, inputs, params):
    if params["common_support"] not in SITE_RULES:
        raise ValueError(f"with sites, common_support is pixel (a pixel counts where it is finite in every sample) or "
                         f"independent; {params['common_support']!r} needs a loop centre or a complete window, which the "
                         "masked diagonal of an on-diagonal window never has")
    matrices = inputs["matrices"]
    clrs = [cooler.Cooler(o.uri) for o in matrices]
    size = clrs[0].binsize
    if params["flank"] % size:
        raise ValueError("flank must align to bins")
    sizes = dict(clrs[0].chromsizes.astype("int64"))
    sites, bedpe = read_sites(inputs, params["chroms"] or clrs[0].chromnames, sizes)
    expected = {o.facts["source_matrix"]: o for o in inputs["expecteds"]}
    views = [view_for(clr, ctx, obj, params) for clr, obj in zip(clrs, matrices)]
    tables = [read_table(expected[o.object_id].path)[0] for o in matrices]
    params = {**params, "expected_value_col": column_of(tables[0].columns, params["expected_value_col"])}
    width = 2 * (params["flank"] // size) + 1
    flip = bool(params.get("flip_negative_strand"))
    joint_rule = params["common_support"] == "pixel"

    def measured(snip_batch, frame, strands):
        """Snip the sites in every matrix (cooltools.pileup on the 1D features), turn '-' sites, apply the support."""
        stacks = snip_batch(frame[["chrom", "start", "end"]])
        if flip:
            minus = np.flatnonzero(np.asarray(strands) == "-")
            for k in minus:
                stacks[:, k] = np.rot90(np.flip(stacks[:, k], axis=1), axes=(1, 2))
        pixels = np.isfinite(stacks)
        if joint_rule:
            pixels = np.broadcast_to(pixels.all(axis=0), stacks.shape)
        return np.where(pixels, stacks, np.nan), pixels

    sums = np.zeros((len(matrices), width, width))
    counts = np.zeros_like(sums, dtype=np.int64)
    per_site = np.full((len(matrices), len(sites)), np.nan)
    per_site_valid = np.zeros((len(matrices), len(sites)), dtype=np.int64)
    values, support = [], []
    # Shifted control (coolpup.py 1.1.0 _control_regions, as the loop mode): each site copied shift_controls times and
    # moved by one random distance in [min_shift, max_shift) with a random sign; measured like the sites.
    n_shifts = params["shift_controls"]
    control_sums = np.zeros_like(sums)
    control_counts = np.zeros_like(counts)
    with batch_snippers(clrs, tables, views, params, sites.chrom.unique(), ctx.nproc) as snip_batch:
        for start in range(0, len(sites), params["batch_size"]):
            batch = sites.iloc[start:start + params["batch_size"]]
            masked, pixels = measured(snip_batch, batch, batch.strand)
            sums += np.nan_to_num(masked).sum(axis=1)
            counts += pixels.sum(axis=1)
            for i in range(len(matrices)):
                per_site[i, start:start + len(batch)] = [insulation_strength(m) for m in masked[i]]
                per_site_valid[i, start:start + len(batch)] = pixels[i].sum(axis=(1, 2))
            for i, (obj, clr) in enumerate(zip(matrices, clrs)):
                support.append(pd.DataFrame(dict(set_id=None, feature_id=batch.feature_id.to_numpy(), sample=obj.facts["sample"],
                    condition=obj.facts["condition"], replicate=obj.facts.get("replicate"), region_id=batch.chrom.to_numpy(),
                    common_support_id="", eligible=np.isfinite(per_site[i, start:start + len(batch)]),
                    n_valid=per_site_valid[i, start:start + len(batch)], n_total=width ** 2,
                    edge_truncated=edge_flags(clr, bedpe.iloc[start:start + params["batch_size"]], params["flank"]))))
        if n_shifts and len(sites):
            draw = np.random.RandomState(params["shift_seed"])
            shift = draw.randint(params["min_shift"], params["max_shift"], len(sites) * n_shifts)
            shift *= draw.choice([-1, 1], len(sites) * n_shifts)
            shifted = pd.concat([sites] * n_shifts, ignore_index=True)
            shifted[["start", "end"]] += shift[:, None]
            for start in range(0, len(shifted), params["batch_size"]):
                batch = shifted.iloc[start:start + params["batch_size"]]
                masked, pixels = measured(snip_batch, batch, batch.strand)
                control_sums += np.nan_to_num(masked).sum(axis=1)
                control_counts += pixels.sum(axis=1)
    yy, xx = np.mgrid[-width // 2 + 1:width // 2 + 1, -width // 2 + 1:width // 2 + 1]
    summary, cells = [], []
    for i, obj in enumerate(matrices):
        sample = obj.facts["sample"]
        base = dict(sample=sample, condition=obj.facts["condition"], replicate=obj.facts.get("replicate"), set_id=None,
                    n_features=len(sites), common_support_id="")
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = sums[i] / counts[i]
        eligible = int(np.isfinite(per_site[i]).sum())
        strength = insulation_strength(mean) if len(sites) else np.nan
        summary.append(dict(base, metric="site_insulation", value=strength, n_eligible=eligible,
                            n_valid=int(counts[i].sum()), n_total=len(sites) * width ** 2,
                            not_evaluable="" if np.isfinite(strength) else "no site with a finite window in the data"))
        values.append(pd.DataFrame(dict(set_id=None, feature_id=sites.feature_id.to_numpy(), sample=sample,
            condition=obj.facts["condition"], replicate=obj.facts.get("replicate"), region_id=sites.chrom.to_numpy(),
            common_support_id="", metric="site_insulation", value=per_site[i],
            n_valid=per_site_valid[i], n_total=width ** 2)))
        if n_shifts:
            with np.errstate(invalid="ignore", divide="ignore"):
                control = control_sums[i] / control_counts[i]
            shared = dict(base, n_eligible=eligible, n_valid=int(control_counts[i].sum()),
                          n_total=len(sites) * n_shifts * width ** 2, not_evaluable="")
            summary.append(dict(shared, metric="site_insulation_shifted_control", value=insulation_strength(control)))
            # coolpup.py normalises a pileup by its control pixel by pixel; the strength is read on that ratio
            with np.errstate(invalid="ignore", divide="ignore"):
                summary.append(dict(shared, metric="site_insulation_over_shifted_control",
                                    value=insulation_strength(mean / control)))
        cells.append(pd.DataFrame(dict(set_id=None, sample=sample, offset_x=xx.ravel(), offset_y=yy.ravel(),
                                       value_sum=sums[i].ravel(), n_valid=counts[i].ravel(), value_mean=mean.ravel())))
    values = pd.concat(values, ignore_index=True) if values else pd.DataFrame(columns=VALUE_COLUMNS)
    support = pd.concat(support, ignore_index=True) if support else pd.DataFrame(columns=SUPPORT_COLUMNS)
    facts = safe(dict(reference=matrices[0].facts.get("reference"), binning=matrices[0].facts.get("binning"),
                      reference_set=[o.object_id for o in inputs["sites"]], feature_kind="site",
                      measured_samples=[o.facts["sample"] for o in matrices], source_matrices=[o.object_id for o in matrices],
                      parameters=params, groups={c: [o.facts["sample"] for o in matrices if o.facts["condition"] == c]
                                                 for c in dict.fromkeys(o.facts["condition"] for o in matrices)},
                      statistic="coolpup.py 1.1.0 insulation strength of the mean O/E on-diagonal pileup "
                                f"(pixels {'finite in every sample' if joint_rule else 'finite in the sample'})",
                      strand="negative-strand sites turned as coolpup.py flip_snip_func" if flip else "not used",
                      depth_operation="none; observed/expected deterministic scaling cancels",
                      shifted_control=dict(n_shifts=n_shifts, min_shift=params["min_shift"], max_shift=params["max_shift"],
                                           seed=params["shift_seed"]) if n_shifts else None))
    key = f"depth_seed{params['depth_seed']}" if params["depth_seed"] is not None else params["result_key"]
    where = f"result/measure_features/{key}/"
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    frames = dict(values=values[VALUE_COLUMNS], support=support[SUPPORT_COLUMNS],
                  summary=pd.DataFrame(summary).reindex(columns=SUMMARY_COLUMNS), cells=pd.concat(cells, ignore_index=True))
    ident = identity(params)
    files = {name: write_table(ctx, where + name + ".parquet", with_identity(frame, ident), facts, tsv=True)
             for name, frame in frames.items()}
    anchors = pd.concat([bedpe, sites[["strand", "feature_id"]]], axis=1)
    write_table(ctx, where + "anchors.parquet", with_identity(anchors, ident), facts, tsv=True)
    scopes = "; ".join(dict.fromkeys(pileup_balance_scope(clr, o, params["weight"]) for clr, o in zip(clrs, matrices)))
    return outputs(files, facts={name: facts for name in files},
                   stats={"n_features": len(sites), "n_samples": len(matrices), "settings": {"balance_scope": scopes,
                          "diagonal mask source": "; ".join(dict.fromkeys(diagonal_mask(clr, params["weight"], params.get("min_diag"))[1] for clr in clrs))}})

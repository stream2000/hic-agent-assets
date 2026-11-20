"""Report the named weight's finite-bin coverage, whether its balancing converged, and the matrix metadata (sum, nnz, storage, count dtype) at every available resolution, plus the raw-count cis fraction and per-chromosome cis contacts, and the share of the cis contacts in distance bands (library composition: the short-range share is the 4DN / CustardPy / Juicer long-range-cis quality number)."""
import json
import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._common import contact_sum, one, output, write_json, write_table


def cis_contacts(clr, chunksize=10_000_000):
    """Raw-count cis and total contacts: a pixel is cis when both bins lie on one chromosome.
    Also the raw cis contacts of each chromosome (both bins on it), in clr.chromnames order."""
    chrom = clr.bins()["chrom"][:].cat.codes.to_numpy()
    per_chrom = np.zeros(len(clr.chromnames), dtype=np.int64)
    cis = total = 0
    with clr.open("r") as h5:
        pixels = h5["pixels"]
        for lo in range(0, int(clr.info["nnz"]), chunksize):
            count = pixels["count"][lo:lo + chunksize]
            first = chrom[pixels["bin1_id"][lo:lo + chunksize]]
            same = first == chrom[pixels["bin2_id"][lo:lo + chunksize]]
            cis += int(count[same].sum())
            total += int(count.sum())
            per_chrom += np.bincount(first[same], weights=count[same], minlength=len(per_chrom)).astype(np.int64)
    return cis, total, dict(zip(clr.chromnames, per_chrom.tolist()))


def label_bp(bp):
    """20000 -> 20kb, 1000000 -> 1mb: the band names of the distance shares."""
    return f"{bp // 1_000_000}mb" if bp % 1_000_000 == 0 else f"{bp // 1000}kb"


def band_names(edges):
    """['lt_20kb', '20kb_100kb', ..., 'ge_10mb'] for the edges [20000, 100000, ..., 10000000]."""
    return ([f"lt_{label_bp(edges[0])}"] + [f"{label_bp(a)}_{label_bp(b)}" for a, b in zip(edges, edges[1:])]
            + [f"ge_{label_bp(edges[-1])}"])


def distance_resolution(clrs, wanted):
    """The resolution the distance bands are read at: the coarsest in the file that is not coarser than `wanted`
    (the cut-offs are bin-start differences, so a bin wider than the first edge would blur it), else the finest."""
    fine = [c for c in clrs if c.binsize <= wanted]
    return max(fine, key=lambda c: c.binsize) if fine else min(clrs, key=lambda c: c.binsize)


def band_counts(clr, chroms, edges, chunksize=5_000_000):
    """Raw contacts of the cis pixels of `chroms` by distance band: the distance of a pixel is the difference of its
    two bin starts (0 on the diagonal), band i holds edges[i-1] <= distance < edges[i] (band 0 below the first edge,
    the last at or above the last edge). The count column as stored, upper triangle, diagonal included."""
    res, bands = clr.binsize, np.zeros(len(edges) + 1, dtype=np.float64)
    with clr.open("r") as h5:
        pixels, offset = h5["pixels"], h5["indexes/bin1_offset"]
        for chrom in chroms:
            lo, hi = clr.extent(chrom)
            first, last = int(offset[lo]), int(offset[hi])
            for start in range(first, last, chunksize):
                stop = min(start + chunksize, last)
                bin1, bin2 = pixels["bin1_id"][start:stop], pixels["bin2_id"][start:stop]
                count = pixels["count"][start:stop]
                cis = bin2 < hi            # bin2 >= bin1 >= lo: both bins are on the chromosome when bin2 < hi
                distance = (bin2[cis].astype(np.int64) - bin1[cis]) * res
                band = np.searchsorted(np.asarray(edges), distance, side="right")
                bands += np.bincount(band, weights=count[cis], minlength=len(edges) + 1)
    return bands.astype(np.int64)


def weight_attributes(clr, weight):
    """Balancing parameters cooler stored with the named weight column (empty if none were stored)."""
    with clr.open("r") as h5:
        attrs = dict(h5["bins"][weight].attrs) if weight in h5["bins"] else {}
    values = {k: (v.item() if hasattr(v, "item") else v) for k, v in attrs.items() if np.ndim(v) == 0}
    return {k: v.decode() if isinstance(v, bytes) else v for k, v in values.items()}


def definitions(weight, attrs):
    """One sentence per metric: what is counted and over which pixels or bins."""
    scope = ("each chromosome balanced separately (cis only)" if attrs.get("cis_only") else
             "one genome-wide balancing over every chromosome in the file")
    settings = ", ".join(f"{k}={attrs[k]}" for k in ("ignore_diags", "mad_max", "min_nnz", "min_count", "cis_only")
                         if k in attrs) or "no balancing parameters stored with the column"
    return {
        "sum": "cooler metadata sum: raw counts of all stored pixels, main diagonal included; upper-triangle "
               "storage, so each off-diagonal pair is counted once",
        "nnz": "cooler metadata nnz: stored non-zero pixels, upper triangle including the main diagonal",
        "has_weight": f"1 if the file has its own weight column '{weight}'; weights are read from the file, not recomputed",
        "valid_fraction": f"bins with a finite '{weight}' value over all bins; '{weight}' as stored in the file: "
                          f"{scope} ({settings})",
        "cis_fraction": CIS_FRACTION,
        "weight_converged": f"1 if cooler balance recorded that '{weight}' converged, 0 if not, empty if the file "
                            "does not record it",
    }


CIS_FRACTION = ('raw counts with both bins on one chromosome over all raw counts (diagonal included), '
                'coarsest resolution')
DEFAULT_EDGES = [20_000, 100_000, 1_000_000, 10_000_000]
CIS_CONTACTS = ("raw counts with both bins on this chromosome (diagonal included) over all raw counts of the file; "
                "the sum over the analysed chromosomes is the depth of the analysed range")


def composition_rows(sample, condition, weight, clrs, params):
    """The library-composition rows of one sample from the cooler(s) holding its pixels: cis_fraction and cis_contacts
    per chromosome (one scan of the coarsest resolution: cis/trans depends only on the chromosomes), and the
    cis_share_<band> rows (one scan of the resolution distance_resolution picks). Shared with the .hic twin
    (matrix_qc_hic), which reads the same two numbers from one resolution converted out of the .hic."""
    rows = []
    # The cis/trans split depends only on chromosomes, not bin size: one scan of the coarsest resolution.
    coarsest = max(clrs, key=lambda clr: clr.binsize)
    cis, total, per_chrom_cis = cis_contacts(coarsest)
    rows.append(dict(sample=sample, condition=condition, bin_size=int(coarsest.binsize),
                     weight=weight, chrom='ALL', metric='cis_fraction', value=cis / total if total else np.nan,
                     numerator=cis, denominator=total, definition=CIS_FRACTION))
    for chrom, contacts in per_chrom_cis.items():
        rows.append(dict(sample=sample, condition=condition, bin_size=int(coarsest.binsize),
                         weight=weight, chrom=chrom, metric='cis_contacts', value=float(contacts),
                         numerator=contacts, denominator=total, definition=CIS_CONTACTS))
    # Library composition: the share of the cis contacts in distance bands, read at the resolution whose bins are not
    # wider than the first edge (the 4DN / CustardPy long-range-cis number is the share at or above 20 kb)
    edges = sorted(int(e) for e in params.get('distance_edges', DEFAULT_EDGES))
    if edges:
        fine = distance_resolution(clrs, int(params.get('distance_resolution', 10000)))
        asked = list(params.get('chroms') or [])
        renamed = _chromnames.rename(asked, fine.chromnames, dict(fine.chromsizes))
        scope = [renamed.get(c, c) for c in asked] if asked else list(fine.chromnames)
        missing = [c for c in scope if c not in fine.chromnames]
        if missing:
            raise ValueError(f"chroms {missing} are not in the matrix (it has {', '.join(fine.chromnames)})")
        names, bands = band_names(edges), band_counts(fine, scope, edges)
        cis_scope = int(bands.sum())
        where_text = f"chromosomes {', '.join(scope)}" if asked else 'every chromosome in the file'
        for name, count, low, high in zip(names, bands, [0] + edges, edges + [None]):
            rows.append(dict(sample=sample, condition=condition, bin_size=int(fine.binsize), weight=weight, chrom='ALL',
                             metric=f"cis_share_{name}", value=count / cis_scope if cis_scope else np.nan,
                             numerator=int(count), denominator=cis_scope,
                             definition=(f"raw cis contacts at distance {label_bp(low) if low else '0'} to "
                                         f"{label_bp(high) if high else 'the chromosome end'} (difference of the two bin starts, "
                                         f"{'' if low else 'diagonal included, '}at {fine.binsize} bp bins) over all raw cis contacts "
                                         f"of {where_text}")))
    return rows


def run(ctx, inputs, params):
    obj = one(inputs, "matrix")
    weight = params.get("weight", "weight")
    groups = cooler.fileops.list_coolers(str(obj.path))
    resolutions = [g for g in groups if g.startswith("/resolutions/")]
    uris = [f"{obj.path}::{g}" for g in resolutions] if resolutions else [obj.uri]
    result, rows, sources = {}, [], {}
    for uri in sorted(uris):
        clr = cooler.Cooler(uri)
        bins = clr.bins()[:]
        has_weight = weight in bins
        valid = np.isfinite(bins[weight]) if has_weight else np.zeros(len(bins), dtype=bool)
        per_chrom = {str(chrom): float(np.mean(valid[bins.chrom == chrom]))
                     for chrom in clr.chromnames}
        fraction = float(np.mean(valid)) if len(bins) else 0.0
        attrs = weight_attributes(clr, weight)
        meaning = definitions(weight, attrs)
        with clr.open("r") as h5:
            count_dtype = str(h5["pixels/count"].dtype)
        total, sources[str(clr.binsize)] = contact_sum(clr)
        # cooler balance() stores whether the iteration converged as an attribute of the weight column.
        converged = bool(attrs["converged"]) if "converged" in attrs else None
        result[str(clr.binsize)] = {
            # Integrity from the file's own metadata; the count column is summed only when the file has no sum.
            "sum": total, "sum_source": sources[str(clr.binsize)], "nnz": int(clr.info["nnz"]),
            "storage_mode": clr.storage_mode, "count_dtype": count_dtype,
            "has_weight": has_weight, "weight": weight if has_weight else None, "weight_attributes": attrs,
            "includes_diagonal": True,
            "valid_fraction": fraction, "per_chrom": per_chrom, "weight_converged": converged,
            "usable_for": ["compartment", "insulation"] if has_weight and fraction > 0 else [],
        }
        base = dict(sample=obj.facts['sample'], condition=obj.facts['condition'],
                    bin_size=int(clr.binsize), weight=weight)
        for metric in ('sum', 'nnz', 'has_weight', 'valid_fraction', 'weight_converged'):
            value = result[str(clr.binsize)][metric]
            value = np.nan if value is None else value
            numerator = int(valid.sum()) if metric == 'valid_fraction' else None
            denominator = len(bins) if metric == 'valid_fraction' else None
            rows.append(dict(base, chrom='ALL', metric=metric, value=float(value),
                             numerator=numerator, denominator=denominator, definition=meaning[metric]))
        for chrom, fraction in per_chrom.items():
            mask = bins.chrom == chrom
            rows.append(dict(base, chrom=chrom, metric='valid_fraction', value=fraction,
                             numerator=int(valid[mask].sum()), denominator=int(mask.sum()),
                             definition=meaning['valid_fraction']))
    rows += composition_rows(obj.facts['sample'], obj.facts['condition'], weight, [cooler.Cooler(uri) for uri in uris], params)
    answer = ctx.staging / 'result/matrix_qc' / obj.facts['sample']
    answer.mkdir(parents=True)
    metrics = write_table(ctx, str(answer.relative_to(ctx.staging) / 'qc_metrics.parquet'),
                          pd.DataFrame(rows), tsv=True)
    (answer / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    (answer / 'README.md').write_text(
        'QC covers every resolution and chromosome stored in the input file. '
        'sum and nnz are cooler metadata over all stored pixels, main diagonal included (upper-triangle storage: '
        'each off-diagonal pair counted once); a file without a stored sum gets the summed count column instead '
        '(sum_source in manifest.json: metadata or pixels). valid_fraction counts bins with a finite value in the file\'s own '
        'weight column; the weights are not recomputed, and their balancing parameters and scope (genome-wide '
        'unless cis_only) are in manifest.json weight_attributes and in the definition column. '
        'cis_fraction is cis raw counts (both bins on one chromosome) over all raw counts, from the count column '
        'of the coarsest resolution; numerator and denominator are the two counts. '
        'cis_contacts (one row per chromosome) is the raw count with both bins on that chromosome, diagonal '
        'included; summing the analysed chromosomes gives the depth of the analysed range. '
        'weight_converged is the converged attribute cooler balance stored on the named weight (1 converged, '
        '0 not, empty when the file does not record it). '
        'Storage mode and count dtype are in manifest.json. '
        'cis_share_<band> rows (distance_edges, by default 20 kb, 100 kb, 1 Mb, 10 Mb) give the share of the raw cis contacts '
        'of the chromosomes in scope in each distance band, from the pixels of the one resolution named in bin_size '
        '(the coarsest not coarser than distance_resolution): the library-composition numbers of the 4DN / CustardPy / '
        'Juicer QC (cis at or above 20 kb), read from the matrix instead of the pairs. '
        'These measurements do not establish scientific usability or a universal pass threshold. '
        'Mapping, duplicate and library complexity statistics cannot be recovered from these matrices.\n')
    out = output("report", write_json(ctx, "qc_report.json", result),
                 facts={"usable_resolutions": result})
    out.files['metrics'] = metrics
    out.facts['metrics'] = dict(sample=obj.facts['sample'], condition=obj.facts['condition'])
    out.stats['settings'] = {'count sum source': sources}
    return out

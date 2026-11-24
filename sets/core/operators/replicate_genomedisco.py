"""Adapt raw cooler pixels to GenomeDISCO and deliver the package's scores."""
from itertools import combinations
import gzip
from pathlib import Path

import cooler
import pandas as pd

from . import _chromnames
from ._common import output, write_table


def export_maps(work, maps, chroms):
    """Write package input with numeric chromosome names and stable sample identifiers."""
    aliases = {f"chr{i}": chrom for i, chrom in enumerate(chroms, 1)}
    shared_sizes = {alias: maps[0].chromsizes[chrom] for alias, chrom in aliases.items()}
    with gzip.open(work / "bins.bed.gz", "wt") as handle:
        for alias, chrom in aliases.items():
            bins = maps[0].bins().fetch(chrom)
            for row in bins.itertuples():
                handle.write(f"{alias}\t{row.start}\t{row.end}\t{alias}:{row.start}\n")

    for i, clr in enumerate(maps):
        matches = _chromnames.rename(chroms, clr.chromnames, clr.chromsizes.to_dict())
        with gzip.open(work / f"map{i}.tsv.gz", "wt") as handle:
            pixels = clr.matrix(balance=False, as_pixels=True, join=True)
            for alias, chrom in aliases.items():
                actual = matches.get(chrom, chrom)
                if clr.chromsizes.get(actual) != shared_sizes[alias]:
                    raise ValueError(f"GenomeDISCO needs aligned chromosome grids for {chrom}")
                raw = pixels.fetch(actual)
                table = pd.DataFrame({
                    "chrom1": alias, "bin1": alias + ":" + raw.start1.astype(str),
                    "chrom2": alias, "bin2": alias + ":" + raw.start2.astype(str), "count": raw["count"],
                })
                table.to_csv(handle, sep="\t", index=False, header=False)
    return {**aliases, "genomewide": "ALL"}


def run(ctx, inputs, params):
    samples = inputs["matrices"]
    maps = [cooler.Cooler(obj.uri) for obj in samples]
    if not 1 <= params["tmin"] <= params["tmax"]:
        raise ValueError("GenomeDISCO requires 1 <= tmin <= tmax")
    if len({clr.binsize for clr in maps}) != 1 or maps[0].binsize is None:
        raise ValueError("GenomeDISCO needs one shared fixed bin size")
    requested = params["chroms"]
    names = maps[0].chromnames
    rename = _chromnames.rename(requested, names, maps[0].chromsizes.to_dict())
    chroms = list(dict.fromkeys(rename.get(c, c) for c in requested)) if requested else names

    work = Path(ctx.tmp)
    aliases = export_maps(work, maps, chroms)
    labels = {f"map{i}": obj.facts["sample"] for i, obj in enumerate(samples)}
    (work / "samples.tsv").write_text("".join(f"{key}\t{key}.tsv.gz\n" for key in labels))
    (work / "pairs.tsv").write_text("".join(f"{a}\t{b}\n" for a, b in combinations(labels, 2)))
    settings = {
        "tmin": params["tmin"], "tmax": params["tmax"], "norm": params["normalization"],
        "transition": "yes" if params["transition"] else "no",
        "removeDiag": "yes" if params["remove_diagonal"] else "no",
        "subsampling": params["subsampling"], "scoresByStep": "no",
    }
    (work / "params.tsv").write_text("".join(f"GenomeDISCO|{k}\t{v}\n" for k, v in settings.items()))
    log, _ = ctx.container.run("concordance", {})
    rows = []
    for alias, chrom in aliases.items():
        path = work / "disco" / "scores" / f"reproducibility.{alias}.txt"
        if not path.is_file():
            raise ctx.container.error(f"GenomeDISCO did not report concordance for {chrom}", log)
        score = pd.read_csv(path, sep="\t")
        score["sample_a"] = score["#Sample1"].map(labels)
        score["sample_b"] = score["Sample2"].map(labels)
        score["chrom"] = chrom
        score["bin_size"] = maps[0].binsize
        rows.append(score.rename(columns={"GenomeDISCO": "genomedisco"}))
    frame = pd.concat(rows, ignore_index=True)[["sample_a", "sample_b", "chrom", "bin_size", "genomedisco"]]
    path = write_table(ctx, "result/replicate_genomedisco/similarity.parquet", frame, tsv=True)
    return output("similarity", path, {}, stats={"n_pairs": len(frame) // len(aliases), "n_chromosomes": len(chroms)})

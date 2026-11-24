"""Expose the registered sample sheet and normalized gene intervals as TSV for R."""

import pandas as pd

from ._common import one, outputs, read_table
from .count_table_to_gene_table import annotation_table


def run(ctx, inputs, params):
    samples = one(inputs, "samples")
    annotation = one(inputs, "annotation")
    sheet = read_table(samples.path)[0]
    side = samples.path.with_name("annotations.parquet")
    if side.exists():
        other = pd.read_parquet(side)
        sheet = sheet.join(other.drop(columns=sheet.columns.intersection(other.columns)))
    folder = ctx.staging / "deseq2_inputs"
    folder.mkdir()
    sheet_path, loci_path = folder / "samples.tsv", folder / "genes.tsv"
    sheet.to_csv(sheet_path, sep="\t", index=False)
    annotation_table(annotation).to_csv(loci_path, sep="\t", index=False)
    return outputs({"samples": sheet_path, "annotation": loci_path},
                   {"samples": samples.facts, "annotation": annotation.facts})

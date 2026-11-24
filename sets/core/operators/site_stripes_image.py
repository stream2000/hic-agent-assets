"""Run coolpuppy's local O/E pileup in the CustardPy image."""
import argparse

import cooler
import numpy as np
import pandas as pd
from coolpuppy import coolpup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cooler_uri")
    parser.add_argument("bed")
    parser.add_argument("view")
    parser.add_argument("expected")
    parser.add_argument("output")
    parser.add_argument("--flank", type=int, required=True)
    parser.add_argument("--ignore-diags", type=int, required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--expected-column", required=True)
    args = parser.parse_args()

    # The CLI's view reader infers an integer column for Juicer names such
    # as "1". The API takes the same tables with their chromosome names.
    anchors = pd.read_table(args.bed, dtype={"chrom": str})
    view = pd.read_table(args.view, dtype={"chrom": str, "name": str})
    expected = pd.read_table(args.expected, dtype={"region1": str, "region2": str}, float_precision="round_trip")
    row = coolpup.pileup(
        cooler.Cooler(args.cooler_uri), anchors, features_format="bed", view_df=view, expected_df=expected,
        expected_value_col=args.expected_column, clr_weight_name=args.weight, flank=args.flank,
        min_diag=args.ignore_diags, flip_negative_strand="strand" in anchors, local=True, nproc=1,
    ).iloc[0]
    # The reference CLI writes O/E as float32 in the .clpy file.
    matrix = np.asarray(row["data"], dtype=np.float32)
    counts = np.asarray(row["num"], dtype=int)
    # Local pileups mirror the upper triangle after averaging. Mirror the support as well.
    counts = np.maximum(counts, counts.T)
    np.savez(args.output, matrix=np.where(counts > 0, matrix, np.nan), counts=counts, n=int(row["n"]))


if __name__ == "__main__":
    main()

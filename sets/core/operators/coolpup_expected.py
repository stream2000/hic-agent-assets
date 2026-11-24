"""Run coolpuppy in the CustardPy image with a typed view and cis expected table."""
import sys

import bioframe
import cooler
import pandas as pd
from coolpuppy.coolpup import pileup
from coolpuppy.lib.io import save_pileup_df


def main(cool, bed, expected, view, weight, size, flank, ignore_diags, out):
    domains = pd.read_csv(bed, sep='\t', dtype={'chrom': str})
    regions = pd.read_csv(view, sep='\t', header=None, names=['chrom', 'start', 'end', 'name'],
                          dtype={'chrom': str, 'name': str})
    # The CLI's BED reader can infer a numeric chrom column (e.g. Juicer's 1, 2, …),
    # which bioframe rejects. The labels in expected must also stay strings.
    view_frame = bioframe.make_viewframe(regions)
    expected_frame = pd.read_csv(expected, sep='\t', dtype={'region1': str, 'region2': str})
    pups = pileup(cooler.Cooler(cool), domains, view_df=view_frame, expected_df=expected_frame,
                  clr_weight_name=weight, local=True, rescale=True, rescale_size=int(size),
                  rescale_flank=float(flank), min_diag=int(ignore_diags), nproc=1)
    save_pileup_df(out, pups)


if __name__ == '__main__':
    main(*sys.argv[1:])

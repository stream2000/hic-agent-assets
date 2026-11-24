"""Several windows of CustardPy's InsulationScore.py from one pass over the matrix, run in the CustardPy image.

The program's own __main__ computes all ten windows (MultiInsulationScore, 100 kb to 1 Mb in 100 kb steps) and writes
one of them. This runs the same lines with the program's own functions (imported from the image's InsulationScore.py:
loadDenseMatrix, the rescale to num4norm reads, MultiInsulationScore, getInsulationScore, inf to 0) and writes the
bedGraph of each asked window, <prefix>.w<window>.<resolution>.bedGraph, byte for byte what
`InsulationScore.py <matrix> <prefix> <chrom> <resolution> --distance <window>` writes for that window.

usage: python custard_multi_insulation.py <matrix> <prefix> <chrom> <resolution> <window,window,...>
"""
import importlib.util
import sys

import numpy as np

PROGRAM = '/opt/micromamba/bin/InsulationScore.py'
NUM4NORM = 10000000   # the program's --num4norm default


def program():
    spec = importlib.util.spec_from_file_location('InsulationScore', PROGRAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)   # its __main__ block does not run on import
    return module


def main(matrix_path, prefix, chrom, resolution, windows):
    IS = program()
    matrix = IS.loadDenseMatrix(matrix_path)
    matrix = matrix * NUM4NORM / np.nansum(matrix)
    MI = IS.MultiInsulationScore(matrix.values, 1000000, 100000, resolution)
    for window in windows:
        df = MI.getInsulationScore(distance=window)
        df = df.replace([np.inf, -np.inf], 0)
        df.columns = ["Insulation Score"]
        df["chr"] = chrom
        df["start"] = df.index
        df["end"] = df["start"] + resolution
        df = df.loc[:, ["chr", "start", "end", "Insulation Score"]]
        df.to_csv(f"{prefix}.w{window}.{resolution}.bedGraph", sep="\t", header=False, index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), [int(w) for w in sys.argv[5].split(',')])

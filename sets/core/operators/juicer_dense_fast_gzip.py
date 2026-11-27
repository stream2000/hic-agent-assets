"""Run CustardPy's converter with gzip level 1 for its temporary dense TSV."""
import runpy
import sys

import pandas as pd


def main():
    to_csv = pd.DataFrame.to_csv

    def write_csv(frame, path, *args, compression="infer", **kwargs):
        if compression == "gzip":
            compression = {"method": "gzip", "compresslevel": 1}
        return to_csv(frame, path, *args, compression=compression, **kwargs)

    pd.DataFrame.to_csv = write_csv
    try:
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        pd.DataFrame.to_csv = to_csv


if __name__ == "__main__":
    main()

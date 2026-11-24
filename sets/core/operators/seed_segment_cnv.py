"""Run the packaged segment-cnv command with fixed random streams."""
import argparse
import functools
import random
import runpy
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pomegranate
from neoloop.cnv import segcnv


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    args, command = parser.parse_known_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    if hasattr(pomegranate, "set_seed"):
        pomegranate.set_seed(args.seed)
    from_samples = segcnv.HiddenMarkovModel.from_samples
    if "random_state : " in from_samples.__doc__:
        segcnv.HiddenMarkovModel = SimpleNamespace(
            from_samples=functools.partial(from_samples, random_state=args.seed)
        )

    script = shutil.which("segment-cnv")
    sys.argv = [script, *command]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

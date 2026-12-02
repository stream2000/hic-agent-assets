"""A balancing pool starts fresh workers and agrees with serial balancing."""
import sys
from pathlib import Path

import hictkpy
import numpy as np
from _fixture import toy
from _hic import balance_with


if __name__ == '__main__':
    clr = toy(Path(sys.argv[1]) / 'map.cool')
    # Exercise the compiled I/O and BLAS libraries before starting the workers.
    hictkpy.File(clr.uri).fetch().sum()
    np.linalg.svd(np.eye(20))
    settings = dict(max_iters=3, chunksize=100)
    serial, _ = balance_with(clr, 1, **settings)
    parallel, _ = balance_with(clr, 2, **settings)
    np.testing.assert_array_equal(serial, parallel)

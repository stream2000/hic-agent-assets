"""h1d's own CLI with one change: CompartmentPC1.makeExpect computes the matrix mean once instead of at every test.

Run inside the CustardPy image in place of `/opt/micromamba/bin/h1d` (registration `container.commands.pc1`):
    /opt/micromamba/bin/python h1d_expect_once.py one PC1 <matrix> <res> <chrom> -o <prefix>

h1d 0.2.10 (h1d/calculateMetrics.py, makeExpect, lines 313-340) smooths the per-diagonal means in a loop that calls
`df.mean()` twice per diagonal and once more per flank step: each call is a pass over the whole n x n matrix, and `df` is
never changed in the loop. For a far diagonal the flank loop can run all n steps (the slice avg[i-flank:i+flank+1] is empty
once i-flank < 0), so the cost depends on the data, not the chromosome length: chr13 (4575 bins at 25 kb) made 320,797
evaluations, about 97 min on one core. Here `df.mean()` is evaluated once, before the loop, and the loop is otherwise the
same text (same comparisons, same widening rule, same float order). The same numpy call on the same array returns the same
double, so the expected matrix, the O/E matrix and the PC1 vector are byte-identical to the unpatched ones.

Upstream has no fix: h1d 0.2.12 (PyPI, the newest) and wangjk321/HiC1Dmetrics master (1392812c) carry the same
calculateMetrics.py as 0.2.10, sha256 f5758d9e... (checked 2026-11-22). The image stays as registered; this file only
replaces the function when the file in the image is that exact one, and stops otherwise. It also seeds numpy's generator, which
h1d's PCA draws its randomized-SVD start from: without it two runs on the same matrix differ in the 9th digit."""
import hashlib
import sys

import numpy as np

PCA_SEED = 0
H1D_0_2_10_CALCULATE_METRICS_SHA256 = 'f5758d9e36b9a25be9ef274600966157544ab26f73e8ba86f2275cb77553d426'


def makeExpect(self, df, smooth):
    num = df.shape[0]
    avg = []
    for i in range(num):
        dig = []
        for j in range(num):
            if (j + i) < num: dig.append(df[j, j + i])
        avg.append(np.mean(dig))

    if smooth == True:
        mean = df.mean()          # h1d 0.2.10 evaluates df.mean() inside the loops below; df does not change there
        for i in range(num):
            if avg[i] < mean:
                for flank in range(num):
                    biggerBin = avg[i - flank:i + flank + 1]
                    if np.sum(biggerBin) >= mean:
                        avg[i] = np.mean(biggerBin)
                        break

    expected = np.zeros((num, num))
    for i in range(num):
        for j in range(num):
            if np.isnan(df[i, j]):
                expected[i, j] = np.nan
            else:
                distance = abs(i - j)
                expected[i, j] = avg[distance]

    return expected


def main():
    import h1d.calculateMetrics as calculateMetrics    # inside the image only; makeExpect above needs numpy alone (tests)
    from h1d.__main__ import CLI
    with open(calculateMetrics.__file__, 'rb') as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != H1D_0_2_10_CALCULATE_METRICS_SHA256:
        sys.exit(f'{calculateMetrics.__file__} has sha256 {digest}, not h1d 0.2.10\'s {H1D_0_2_10_CALCULATE_METRICS_SHA256}: '
                 'the makeExpect replacement in h1d_expect_once.py was written against that file only')
    calculateMetrics.CompartmentPC1.makeExpect = makeExpect
    # getPC1 fits sklearn PCA(n_components=5) with the default solver, which for a matrix over 500 x 500 is the randomized
    # SVD, started from numpy's global generator (random_state=None) and so seeded from the OS. The vector it returns differs
    # in the 9th digit from run to run, and a value near a tie of the 6 decimals h1d writes (-0.0071425) rounds either way.
    # A fixed seed makes the PC1 the same bits on every run (the seed is not a parameter: it picks no analysis choice).
    np.random.seed(PCA_SEED)
    sys.argv[0] = 'h1d'
    CLI()


if __name__ == '__main__':
    main()

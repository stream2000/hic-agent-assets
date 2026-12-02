"""map_weights' ICE fits with the pixels held in memory (_split.in_memory_fits: _genome_fit and _cis_fit) give the same
weights, bit for bit, as cooler 0.9.3's stock fits that read every chunk from disk at every pass: genome-wide and
cis-only, several chunks, one and two worker processes, ignore_diags, mad_max, min_nnz, a blacklist of masked contigs,
a warm start (x0), a fit stopped at its iteration cap. The scale, variance and convergence flags agree too. Then
map_weights on a map with no weight column recovers it genome-wide through the in-memory fit, with the same weights
as the stock fit with the recorded settings.
On a real 10 kb map with 100 M pixels: identical weights; map_weights 239 s against 837 s for the stock fit."""
import shutil
import sys
import warnings
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job  # noqa: F401  (puts the recipes on the path)
from _hic import balance_with
from _split import in_memory_fits


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    BIN = 1000
    rng = np.random.default_rng(11)
    warnings.simplefilter('ignore')

    sizes = {'chr1': 120 * BIN, 'chr2': 80 * BIN, 'chrY': 20 * BIN, 'chrUn_x': 6 * BIN}
    bins = cooler.binnify(pd.Series(sizes), BIN)
    pixels = []
    for i in range(len(bins)):
        for j in range(i, len(bins)):
            same = bins.chrom.iat[i] == bins.chrom.iat[j]
            if (same and j - i < 40 and rng.random() < 0.8) or (not same and rng.random() < 0.01):
                if bins.chrom.iat[i] == 'chrY' and rng.random() < 0.9:          # a sparse contig
                    continue
                pixels.append((i, j, int(rng.integers(1, 30)) + (300 // (1 + j - i) if same else 0)))
    source = root / 'src.cool'
    cooler.create_cooler(str(source), bins, pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count']))
    blacklist = np.flatnonzero(bins.chrom.isin(['chrY', 'chrUn_x']).to_numpy())

    cases = [
        dict(cis_only=False, max_iters=200, chunksize=7_000),
        dict(cis_only=False, max_iters=1000, chunksize=5_000, blacklist=blacklist, mad_max=3, min_nnz=5),
        dict(cis_only=False, max_iters=7, chunksize=9_000, ignore_diags=1),                # stops at the cap
        dict(cis_only=True, max_iters=1000, chunksize=4_000, ignore_diags=2),
        dict(cis_only=False, max_iters=200, chunksize=7_000, warm=True),
    ]
    compared = 0
    for k, case in enumerate(cases):
        for nproc in (1, 2):
            kw = {key: value for key, value in case.items() if key != 'warm'}
            if case.get('warm'):
                kw['x0'] = rng.uniform(0.8, 1.2, len(bins))
            got = {}
            for mode in ('stock', 'memory'):
                path = root / f'{mode}-{k}-{nproc}.cool'
                shutil.copy(source, path)
                clr = cooler.Cooler(str(path))
                fit = dict(kw, x0=kw['x0'].copy()) if 'x0' in kw else kw      # cooler fits x0 in place
                if mode == 'memory':
                    with in_memory_fits():
                        bias, stats = balance_with(clr, nproc, **fit)
                else:
                    bias, stats = balance_with(clr, nproc, **fit)
                got[mode] = (np.asarray(bias, float), stats)
            (a, sa), (b, sb) = got['stock'], got['memory']
            assert np.array_equal(np.isnan(a), np.isnan(b)), (k, nproc, 'NaN bins')
            assert np.array_equal(a[np.isfinite(a)], b[np.isfinite(b)]), (k, nproc, np.nanmax(np.abs(a - b)))
            for key in ('scale', 'var', 'converged'):
                assert np.array_equal(np.asarray(sa[key], float), np.asarray(sb[key], float), equal_nan=True), (k, nproc, key)
            compared += 1

    import cooler.balance as ice
    assert ice._balance_genomewide.__name__ == '_balance_genomewide' and ice._balance_cisonly.__name__ == '_balance_cisonly'

    # map_weights end to end: no weight column -> genome-wide recovery through the in-memory fit
    result = job(root / 'job', 'map_weights.py', {'map': str(source)},
                 {'resolution': BIN, 'weight': 'weight', 'chroms': 'all', 'scope': 'stored'})
    facts = result['facts']
    assert facts['recovered'] and facts['weight_scope'] == 'genome-wide', facts
    recovered = cooler.Cooler(result['files']['cool']).bins()[:]['weight'].to_numpy(float)
    path = root / 'stock-recorded.cool'
    shutil.copy(source, path)
    settings = facts['recovery']['settings']
    masked = facts['recovery'].get('masked_chromosomes') or []
    stock = dict(settings, **({'blacklist': np.flatnonzero(bins.chrom.isin(masked).to_numpy())} if masked else {}))
    bias, _ = balance_with(cooler.Cooler(str(path)), 1, **stock)
    assert np.array_equal(np.isnan(recovered), np.isnan(bias)) and np.array_equal(recovered[np.isfinite(recovered)],
                                                                              bias[np.isfinite(bias)]), 'map_weights'
    print(f'PASS in-memory ICE equals the stock cooler fits bit for bit in {compared} settings x nproc cases; map_weights '
          f'recovers a missing weight genome-wide with the stock weights ({facts["recovery"]["attempts"]})')


if __name__ == '__main__':      # nproc 2 spawns workers that import this file
    main()

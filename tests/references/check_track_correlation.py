"""insulation_track_correlation (recipes/track_correlation.py) on four synthetic tracks on chr1, chr2 and chrX (40 bins
each, some bins not finite), against numpy.corrcoef: each pair's r over the bins finite in both, every chromosome
pooled (correlation.tsv), on each chromosome alone (by_chrom.tsv), and pooled over each chromosome part, the autosomes
and X apart (parts.tsv). X carries a level the two conditions differ by, so the pooled r and the autosome r differ. The
same tracks without X give no parts.tsv. A1 and A2 again with the bare names (1, 2, X) are the same tracks: each with
its renamed copy gives r = 1, pooled, on each chromosome and on each part. The rows of cases.yaml (track_correlation/*) archive the recipe's outputs on
the files this script writes into its folder (tests/data/track_correlation/)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fixture import job, parameters  # noqa: E402

CHROMS = ('chr1', 'chr2', 'chrX')
N, BIN = 40, 10_000
SAMPLES = (('A1', 'A'), ('A2', 'A'), ('B1', 'B'), ('B2', 'B'))


def tracks(root, rng):
    shared = {c: np.sin(np.arange(N) / 3 + k) for k, c in enumerate(CHROMS)}
    paths = {}
    for label, group in SAMPLES:
        rows = []
        for c in CHROMS:
            v = shared[c] + rng.normal(scale=0.4, size=N) + (1.5 if c == 'chrX' and group == 'B' else 0)
            v[rng.random(N) < 0.1] = np.nan
            rows += [{'chrom': c, 'start': i * BIN, 'end': (i + 1) * BIN, 'is_bad_bin': False,
                      'log2_insulation_score': v[i], 'n_valid_pixels': 10, 'boundary_strength': '',
                      'is_boundary': False, 'evaluable': True, 'window_bp': 30_000} for i in range(N)]
        t = pd.DataFrame(rows)
        paths[label] = root / f'{label}.tsv'
        t.to_csv(paths[label], sep='\t', index=False, float_format='%.17g')
        t[t.chrom != 'chrX'].to_csv(root / f'{label}-auto.tsv', sep='\t', index=False, float_format='%.17g')
        if group == 'A':
            t.assign(chrom=t.chrom.str.removeprefix('chr')).to_csv(root / f'{label}-bare.tsv', sep='\t', index=False,
                                                                   float_format='%.17g')
    return paths


def r_of(a, b, sel):
    x, y = a.log2_insulation_score.to_numpy()[sel], b.log2_insulation_score.to_numpy()[sel]
    ok = np.isfinite(x) & np.isfinite(y)
    return int(ok.sum()), float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__import__('tempfile').mkdtemp())
    root.mkdir(parents=True, exist_ok=True)
    paths = tracks(root, np.random.default_rng(11))
    entries = [{'label': s, 'group': g, 'path': str(paths[s])} for s, g in SAMPLES]
    res = job(root / 'x', 'track_correlation.py', {'tracks': entries}, parameters('insulation_track_correlation'))
    corr = pd.read_csv(res['tables']['correlation'], sep='\t')
    by_chrom = pd.read_csv(res['tables']['by_chrom'], sep='\t')
    parts = pd.read_csv(res['tables']['parts'], sep='\t')
    t = {s: pd.read_csv(paths[s], sep='\t') for s, _ in SAMPLES}
    chrom = t['A1'].chrom.to_numpy()
    for row in corr.itertuples():
        a, b = t[row.sample_a], t[row.sample_b]
        assert (row.n_bins, row.r) == (r_of(a, b, np.ones(len(chrom), bool))[0], row.r)
        assert np.isclose(row.r, r_of(a, b, np.ones(len(chrom), bool))[1], rtol=1e-12), row
        for c in CHROMS:
            got = by_chrom[(by_chrom.sample_a == row.sample_a) & (by_chrom.sample_b == row.sample_b) & (by_chrom.chrom == c)].iloc[0]
            n, r = r_of(a, b, chrom == c)
            assert got.n_bins == n and np.isclose(got.r, r, rtol=1e-12), (got, n, r)
        mine = parts[(parts.sample_a == row.sample_a) & (parts.sample_b == row.sample_b)].set_index('part')
        assert list(mine.index) == ['autosomes', 'chrX'] and mine.loc['autosomes', 'chroms'] == 'chr1, chr2', mine
        for part, sel in (('autosomes', chrom != 'chrX'), ('chrX', chrom == 'chrX')):
            n, r = r_of(a, b, sel)
            assert mine.loc[part, 'n_bins'] == n and np.isclose(mine.loc[part, 'r'], r, rtol=1e-12), (mine, part, n, r)
        assert mine.n_bins.sum() == row.n_bins, (mine, row)
    across = corr[~corr.same_condition]
    auto = parts[(parts.part == 'autosomes') & ~parts.same_condition]
    print(f'pooled r across conditions {across.r.mean():.3f}, autosomes {auto.r.mean():.3f}')
    assert abs(across.r.mean() - auto.r.mean()) > 0.05, (across.r.mean(), auto.r.mean())   # X's level enters the pooled r
    auto_entries = [{**e, 'path': str(root / f'{e["label"]}-auto.tsv')} for e in entries]
    res = job(root / 'auto', 'track_correlation.py', {'tracks': auto_entries}, parameters('insulation_track_correlation'))
    assert 'parts' not in res['tables'], res
    # the same tracks under the other spelling of their chromosome names: one chromosome each, r = 1 with the copy
    alias = [e for e in entries if e['group'] == 'A'] + [{'label': f'{e["label"]}b', 'group': 'B',
                                                          'path': str(root / f'{e["label"]}-bare.tsv')}
                                                         for e in entries if e['group'] == 'A']
    res = job(root / 'alias', 'track_correlation.py', {'tracks': alias}, parameters('insulation_track_correlation'))
    corr, by_chrom, parts = (pd.read_csv(res['tables'][k], sep='\t') for k in ('correlation', 'by_chrom', 'parts'))
    for table in (corr, by_chrom, parts):
        copy = table[table.sample_a + 'b' == table.sample_b]
        assert len(copy) and np.allclose(copy.r, 1, rtol=0, atol=1e-12), table
    assert set(by_chrom.chrom) == set(CHROMS) and list(parts.part.unique()) == ['autosomes', 'chrX'], (by_chrom, parts)
    a = corr.set_index(['sample_a', 'sample_b']).r
    assert np.isclose(a[('A1', 'A2b')], r_of(t['A1'], t['A2'], np.ones(len(chrom), bool))[1], rtol=1e-12), corr
    print('ok: track r pooled, per chromosome and per part against numpy.corrcoef; the bare names are the same chromosomes')


if __name__ == '__main__':
    main()

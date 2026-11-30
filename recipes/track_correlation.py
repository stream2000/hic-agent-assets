"""insulation_track_correlation: Pearson r of the insulation tracks of every pair of samples.

Inputs: tracks ([{label, path, group}] insulation_track tables, one window and resolution).
Params: method (pearson | spearman).

Outputs: correlation.tsv (one row per unordered pair: sample_a, sample_b, condition_a, condition_b, same_condition,
n_bins = bins with a finite score in both, r), matrix.tsv (sample x sample r) and by_chrom.tsv (each pair on each
chromosome alone: separate homologues of a phased map, or a chromosome that behaves differently)."""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from _boundary import read_tracks
from _hic import Timer, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    series = {s: t.set_index(['chrom', 'start']).log2_insulation_score.astype(float) for s, t in tracks.items()}
    rows = []
    names = list(series)
    M = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b in itertools.combinations(names, 2):
        x = series[a]
        y = series[b].reindex(x.index)
        ok = np.isfinite(x.to_numpy()) & np.isfinite(y.to_numpy())
        if ok.sum() < 3:
            r = np.nan
        elif p['method'] == 'spearman':
            r = float(stats.spearmanr(x.to_numpy()[ok], y.to_numpy()[ok])[0])
        else:
            r = float(stats.pearsonr(x.to_numpy()[ok], y.to_numpy()[ok])[0])
        rows.append({'sample_a': a, 'sample_b': b, 'condition_a': groups[a], 'condition_b': groups[b],
                     'same_condition': groups[a] == groups[b], 'window_bp': window, 'n_bins': int(ok.sum()), 'r': r})
        M.loc[a, b] = M.loc[b, a] = r
    pd.DataFrame(rows).to_csv(out / 'correlation.tsv', sep='\t', index=False, float_format='%.17g')
    chrom_rows = []
    chroms = list(dict.fromkeys(c for t in tracks.values() for c in t.chrom.astype(str)))
    for a, b in itertools.combinations(names, 2):
        x = series[a]
        y = series[b].reindex(x.index)
        for c in chroms:
            sel = (x.index.get_level_values(0).astype(str) == c)
            xv, yv = x.to_numpy()[sel], y.to_numpy()[sel]
            ok = np.isfinite(xv) & np.isfinite(yv)
            if ok.sum() < 3:
                r = np.nan
            elif p['method'] == 'spearman':
                r = float(stats.spearmanr(xv[ok], yv[ok])[0])
            else:
                r = float(stats.pearsonr(xv[ok], yv[ok])[0])
            chrom_rows.append({'sample_a': a, 'sample_b': b, 'chrom': c, 'n_bins': int(ok.sum()), 'r': r})
    pd.DataFrame(chrom_rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
    M.to_csv(out / 'matrix.tsv', sep='\t', float_format='%.6g')
    facts = {'window_bp': window, 'bin_size': size, 'method': p['method'], 'samples': names, 'seconds': timer.seconds(),
             'definition': f'{p["method"]} r of the log2 insulation scores over the bins finite in both samples, all '
                           'analysed chromosomes pooled; no smoothing, no test'}
    write_result(job, tables={'correlation': out / 'correlation.tsv', 'matrix': out / 'matrix.tsv',
                              'by_chrom': out / 'by_chrom.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

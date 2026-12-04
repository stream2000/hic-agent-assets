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
from _hic import Timer, _bare, part_of, read_job, split_parts, write_result


def correlate(x, y, sel, method):
    """(bins finite in both among sel, r over them; NaN under three bins)."""
    xv, yv = x[sel], y[sel]
    ok = np.isfinite(xv) & np.isfinite(yv)
    if ok.sum() < 3:
        return int(ok.sum()), np.nan
    f = stats.spearmanr if method == 'spearman' else stats.pearsonr
    return int(ok.sum()), float(f(xv[ok], yv[ok])[0])


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    # one chromosome spelled two ways ('X' on one track, 'chrX' on another) is one: every track takes the first spelling
    # seen, so the bins are aligned on it (and by_chrom and the parts name it once)
    spelling = {}
    for t in tracks.values():
        for c in t.chrom.astype(str).unique():
            spelling.setdefault(_bare(c), c)
    tracks = {s: t.assign(chrom=[spelling[_bare(c)] for c in t.chrom.astype(str)]) for s, t in tracks.items()}
    series = {s: t.set_index(['chrom', 'start']).log2_insulation_score.astype(float) for s, t in tracks.items()}
    names = list(series)
    chroms = list(dict.fromkeys(c for t in tracks.values() for c in t.chrom.astype(str)))
    parts = split_parts(chroms)
    M = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    rows, chrom_rows, part_rows = [], [], []
    for a, b in itertools.combinations(names, 2):
        x = series[a]
        xv, yv = x.to_numpy(), series[b].reindex(x.index).to_numpy()
        chrom = x.index.get_level_values(0).astype(str).to_numpy()
        pair = {'sample_a': a, 'sample_b': b, 'condition_a': groups[a], 'condition_b': groups[b],
                'same_condition': groups[a] == groups[b], 'window_bp': window}
        n, r = correlate(xv, yv, np.ones(len(xv), bool), p['method'])
        rows.append({**pair, 'n_bins': n, 'r': r})
        M.loc[a, b] = M.loc[b, a] = r
        for c in chroms:
            n, r = correlate(xv, yv, chrom == c, p['method'])
            chrom_rows.append({'sample_a': a, 'sample_b': b, 'chrom': c, 'n_bins': n, 'r': r})
        of = np.asarray(part_of(chrom, parts), dtype=object)
        for name, members in parts.items():
            n, r = correlate(xv, yv, of == name, p['method'])
            part_rows.append({**pair, 'part': name, 'chroms': ', '.join(members), 'n_bins': n, 'r': r})
    tables = {'correlation': out / 'correlation.tsv', 'matrix': out / 'matrix.tsv', 'by_chrom': out / 'by_chrom.tsv'}
    pd.DataFrame(rows).to_csv(tables['correlation'], sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(chrom_rows).to_csv(tables['by_chrom'], sep='\t', index=False, float_format='%.17g')
    if part_rows:
        tables['parts'] = out / 'parts.tsv'
        pd.DataFrame(part_rows).to_csv(tables['parts'], sep='\t', index=False, float_format='%.17g')
    M.to_csv(tables['matrix'], sep='\t', float_format='%.6g')
    facts = {'window_bp': window, 'bin_size': size, 'method': p['method'], 'samples': names, 'seconds': timer.seconds(),
             'definition': f'{p["method"]} r of the log2 insulation scores over the bins finite in both samples, all '
                           'analysed chromosomes pooled; no smoothing, no test'}
    write_result(job, tables=tables, facts=facts)


if __name__ == '__main__':
    main()

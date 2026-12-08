"""insulation_variance: the spread of one sample's insulation score track.

Inputs: track (insulation_track's track table of this sample).
Params: ddof, slow_window.

Outputs: variance.tsv (one row, every analysed chromosome pooled) and by_chrom.tsv (the same per chromosome):
- residual_iqr: the interquartile range of the scores after the slow variation is taken out: per chromosome, each
  evaluable bin's score minus the mean of the evaluable scores centred on it over slow_window (bins i - h .. i + h,
  h = slow_window // bin size // 2; the mean only where at least h + 1 of those 2h + 1 bins are evaluable), pooled;
  n_residual bins read;
- iqr: the interquartile range of the scores themselves (75th minus 25th percentile, numpy's linear interpolation);
- variance (population variance, ddof), sd, mean and n_evaluable of the scores.
Evaluable is the track's own mask (finite score, centre not a bad bin, the window inside the chromosome and holding
cooltools' min_frac_valid_pixels share of valid pixels): the bins outside it sit at chromosome ends and next to masked
bins, their scores spread several times wider than the rest and differ between maps with the depth, so they would set
much of the spread of a flat track."""
import numpy as np
import pandas as pd

from _boundary import read_track
from _hic import Timer, read_job, split_parts, write_result


def iqr(x):
    return float(np.subtract(*np.percentile(x, [75, 25]))) if x.size else np.nan


def residuals(track, slow_bins):
    """Each evaluable bin's score minus the centred mean of the evaluable scores within slow_bins // 2 bins on either
    side (on its chromosome, by position), where at least half of those bins are evaluable; NaN elsewhere."""
    h = slow_bins // 2
    out = []
    for _, g in track.groupby('chrom', sort=False):
        g = g.sort_values('start')
        s = g.log2_insulation_score.to_numpy(float)
        ok = g.evaluable.to_numpy(bool) & np.isfinite(s)
        x = np.where(ok, s, 0.0)
        total = np.r_[0.0, np.cumsum(x)]
        count = np.r_[0, np.cumsum(ok)]
        lo = np.clip(np.arange(len(s)) - h, 0, len(s))
        hi = np.clip(np.arange(len(s)) + h + 1, 0, len(s))
        n = count[hi] - count[lo]
        with np.errstate(invalid='ignore', divide='ignore'):
            slow = np.where(n >= h + 1, (total[hi] - total[lo]) / n, np.nan)
        out.append(pd.Series(np.where(ok, s - slow, np.nan), index=g.index))
    return pd.concat(out).reindex(track.index) if out else pd.Series(dtype=float)


def stats(track, ddof):
    s = track.log2_insulation_score.to_numpy(float)[track.evaluable.to_numpy(bool)]
    r = track.residual.to_numpy(float)
    r = r[np.isfinite(r)]
    return {'n_evaluable': int(s.size), 'mean': float(s.mean()) if s.size else np.nan,
            'residual_iqr': iqr(r), 'n_residual': int(r.size), 'iqr': iqr(s),
            'variance': float(s.var(ddof=ddof)) if s.size > ddof else np.nan,
            'sd': float(s.std(ddof=ddof)) if s.size > ddof else np.nan}


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    track = read_track(job['inputs']['track'])
    ddof = int(p['ddof'])
    window = int(track.window_bp.iloc[0])
    size = int((track.end - track.start).mode().iloc[0])
    slow_bins = max(int(p['slow_window']) // size, 1)
    track['residual'] = residuals(track, slow_bins)
    row = {'window_bp': window, 'slow_window_bp': (slow_bins // 2 * 2 + 1) * size, **stats(track, ddof)}
    pd.DataFrame([row]).to_csv(out / 'variance.tsv', sep='\t', index=False, float_format='%.17g')
    rows = [{'chrom': c, 'window_bp': window, **stats(g, ddof)} for c, g in track.groupby('chrom', sort=False)]
    pd.DataFrame(rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
    tables = {'variance': out / 'variance.tsv', 'by_chrom': out / 'by_chrom.tsv'}
    parts = split_parts(track.chrom.astype(str))
    if parts:           # the same pooled over each chromosome part (the autosomes and X apart)
        pd.DataFrame([{'part': name, 'chroms': ', '.join(members), 'window_bp': window,
                       **stats(track[track.chrom.astype(str).isin(members)], ddof)} for name, members in parts.items()]
                     ).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    notes = []
    if not row['n_residual'] and row['n_evaluable']:
        notes.append(f'no bin has a slow mean: no chromosome holds half of a {row["slow_window_bp"]} bp stretch of '
                     'evaluable bins, so residual_iqr is empty (give a smaller slow_window, or read iqr)')
    facts = {'window_bp': window, 'ddof': ddof, 'bins': int(len(track)), 'seconds': timer.seconds(),
             'bins_not_evaluable': int((~track.evaluable).sum()), 'slow_window_bp': row['slow_window_bp'],
             'definition': 'cooltools log2 insulation scores of the track\'s evaluable bins, every analysed chromosome '
                           f'pooled: residual_iqr = IQR of each score minus the centred mean over {row["slow_window_bp"]} '
                           'bp (at least half of it evaluable); iqr = IQR of the scores; variance with ddof '
                           f'{ddof}; bins outside the track\'s evaluable mask are left out'}
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

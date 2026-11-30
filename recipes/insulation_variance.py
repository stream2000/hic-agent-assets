"""insulation_variance: the spread of one sample's insulation score track.

Inputs: track (insulation_track's track table of this sample).
Params: ddof.

Outputs: variance.tsv (one row: variance = population variance of the finite log2 insulation scores, all analysed
chromosomes pooled before centring; n_finite; sd; mean) and by_chrom.tsv (the same per chromosome)."""
import numpy as np
import pandas as pd

from _boundary import read_track
from _hic import Timer, read_job, write_result


def stats(scores, ddof):
    s = scores[np.isfinite(scores)]
    return {'n_finite': int(s.size), 'mean': float(s.mean()) if s.size else np.nan,
            'variance': float(s.var(ddof=ddof)) if s.size > ddof else np.nan,
            'sd': float(s.std(ddof=ddof)) if s.size > ddof else np.nan}


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    track = read_track(job['inputs']['track'])
    ddof = int(p['ddof'])
    window = int(track.window_bp.iloc[0])
    row = {'window_bp': window, **stats(track.log2_insulation_score.to_numpy(float), ddof)}
    pd.DataFrame([row]).to_csv(out / 'variance.tsv', sep='\t', index=False, float_format='%.17g')
    rows = [{'chrom': c, 'window_bp': window, **stats(g.log2_insulation_score.to_numpy(float), ddof)}
            for c, g in track.groupby('chrom', sort=False)]
    pd.DataFrame(rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
    facts = {'window_bp': window, 'ddof': ddof, 'bins': int(len(track)), 'seconds': timer.seconds(),
             'definition': 'variance of the finite cooltools log2 insulation scores of the track, every analysed '
                           f'chromosome pooled (ddof {ddof}); bins without a finite score are left out'}
    write_result(job, tables={'variance': out / 'variance.tsv', 'by_chrom': out / 'by_chrom.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

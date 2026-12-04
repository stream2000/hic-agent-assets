"""insulation_variance: the spread of one sample's insulation score track.

Inputs: track (insulation_track's track table of this sample).
Params: ddof.

Outputs: variance.tsv (one row: variance = population variance of the log2 insulation scores of the track's evaluable
bins, all analysed chromosomes pooled before centring; n_evaluable; sd; mean) and by_chrom.tsv (the same per
chromosome). Evaluable is the track's own mask (finite score, centre not a bad bin, the window inside the chromosome and
holding cooltools' min_frac_valid_pixels share of valid pixels): the bins outside it sit at chromosome ends and next to
masked bins, their scores spread several times wider than the rest and differ between maps with the depth, so they
would set much of the variance of a flat track."""
import numpy as np
import pandas as pd

from _boundary import read_track
from _hic import Timer, read_job, write_result


def stats(track, ddof):
    s = track.log2_insulation_score.to_numpy(float)[track.evaluable.to_numpy(bool)]
    return {'n_evaluable': int(s.size), 'mean': float(s.mean()) if s.size else np.nan,
            'variance': float(s.var(ddof=ddof)) if s.size > ddof else np.nan,
            'sd': float(s.std(ddof=ddof)) if s.size > ddof else np.nan}


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    track = read_track(job['inputs']['track'])
    ddof = int(p['ddof'])
    window = int(track.window_bp.iloc[0])
    row = {'window_bp': window, **stats(track, ddof)}
    pd.DataFrame([row]).to_csv(out / 'variance.tsv', sep='\t', index=False, float_format='%.17g')
    rows = [{'chrom': c, 'window_bp': window, **stats(g, ddof)}
            for c, g in track.groupby('chrom', sort=False)]
    pd.DataFrame(rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
    facts = {'window_bp': window, 'ddof': ddof, 'bins': int(len(track)), 'seconds': timer.seconds(),
             'bins_not_evaluable': int((~track.evaluable).sum()),
             'definition': 'variance of the cooltools log2 insulation scores of the track\'s evaluable bins, every '
                           f'analysed chromosome pooled (ddof {ddof}); bins outside the track\'s evaluable mask are left '
                           'out'}
    write_result(job, tables={'variance': out / 'variance.tsv', 'by_chrom': out / 'by_chrom.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

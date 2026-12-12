"""reference_track: the mean of several samples' E1 tracks, bin by bin (a shared baseline for fixed A/B classes).

Inputs: tracks: [{label, path}] tables with chrom/start/end/<column>. Params: column, min_samples.
Output: reference.tsv chrom start end E1 n_samples. A bin gets a value when at least min_samples tracks have one there.
This averages per-sample E1 tracks; it is not the E1 of a pooled (summed) map. Both are used in the literature for a
fixed baseline; this one needs no extra map and keeps each sample's own phasing."""
import pandas as pd

from _hic import Timer, align_track, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['column']
    frames, names = [], {}
    for item in job['inputs']['tracks']:
        t = pd.read_csv(item['path'], sep='\t', usecols=['chrom', 'start', 'end', col])
        t = align_track(t, names, item['label'])
        frames.append(t.set_index(['chrom', 'start', 'end'])[col].rename(item['label']))
    wide = pd.concat(frames, axis=1)
    n = wide.notna().sum(axis=1)
    mean = wide.mean(axis=1, skipna=True).where(n >= int(p['min_samples']))
    table = pd.DataFrame({'E1': mean, 'n_samples': n}).reset_index()
    table.to_csv(out / 'reference.tsv', sep='\t', index=False, float_format='%.6g')
    # sign agreement of each member with the mean (how well the baseline represents its members)
    agree = {label: float(((wide[label] > 0) == (mean > 0))[wide[label].notna() & mean.notna()].mean())
             for label in wide.columns}
    facts = {'members': list(wide.columns), 'bins_with_value': int(mean.notna().sum()),
             'member_sign_agreement_with_mean': agree, 'seconds': timer.seconds()}
    write_result(job, tables={'reference': out / 'reference.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

"""Dixon raw directionality index over each bin's upstream and downstream contacts."""
from _directionality import read_track
from _hic import read_job, write_result


def main():
    job, out = read_job()
    params = job['params']
    track, bin_size = read_track(job['inputs']['map'], params)
    path = out / 'track.tsv'
    track.to_csv(path, sep='\t', index=False)
    evaluable = int(track.di.notna().sum())
    counts = track.groupby('chrom', sort=False).di.agg(['size', 'count'])
    empty = counts.index[counts['count'] == 0].tolist()
    notes = [f'{evaluable} of {len(track)} bins have a DI over {params["di_window"]} bp on each side '
             f'({params["weight"]}, ends={params["ends"]}).']
    if empty:
        notes.append('Chromosomes with no evaluable DI: ' + ', '.join(empty))
    write_result(job, tables={'track': path}, notes=notes,
                 facts={'bin_size': bin_size, 'n_bins': len(track), 'n_evaluable': evaluable,
                        'bins_by_chrom': counts.to_dict('index')})


if __name__ == '__main__':
    main()

"""compartment_profiles: the E1 tracks of several samples along one chromosome, or every chromosome side by side
(chrom genome; CustardPy plotCompartmentGenome), one row each, grouped by condition (Johnstone et al. 2020 Fig. 2A: chr6
PC1 of tissues and cell lines), with the baseline on top when given.

Inputs: tracks: [{label, path, group}] E1 tables; reference (optional): a baseline track.
Params: chrom ('first' = the first chromosome with values; 'genome' = every chromosome with values in the first track,
in its order), column, start, end (bp; null = whole chromosome; one chromosome only).
Outputs: profiles.tsv (bins x samples: chrom, start, the column per sample)."""
import pandas as pd

from _hic import Timer, align_chroms, name_map, read_job, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['column']
    items = list(job['inputs']['tracks'])
    chrom = p['chrom']
    t0 = pd.read_csv(items[0]['path'], sep='\t', usecols=['chrom', col])
    with_values = list(dict.fromkeys(t0.loc[t0[col].notna(), 'chrom'].astype(str)))
    if not with_values:
        raise ValueError(f'the first track has no {col} values')
    genome = str(chrom).lower() == 'genome'
    if genome and (p.get('start') is not None or p.get('end') is not None):
        raise ValueError('start= and end= cut one chromosome; chrom genome draws every chromosome whole')
    if chrom in (None, 'first'):   # the first chromosome of the first track that has values
        chrom = with_values[0]
    wanted = with_values if genome else list(name_map([str(chrom)], with_values, join=('chrom', 'first track')).values())
    if job['inputs'].get('reference'):
        items = [{'label': 'baseline', 'path': job['inputs']['reference'], 'group': 'baseline'}] + items
    frames = []
    groups = {}
    for item in items:
        t = pd.read_csv(item['path'], sep='\t', usecols=['chrom', 'start', 'end', col])
        t = align_chroms(t, wanted, (item['label'], 'requested chromosomes'))
        t = t[t.chrom.isin(wanted)]
        if p.get('start') is not None:
            t = t[t.end > int(p['start'])]
        if p.get('end') is not None:
            t = t[t.start < int(p['end'])]
        frames.append(t.set_index(['chrom', 'start'])[col].rename(item['label']))
        groups[item['label']] = item.get('group', '')
    wide = pd.concat(frames, axis=1)
    wide = wide.loc[sorted(wide.index, key=lambda i: (wanted.index(i[0]), i[1]))]
    wide.to_csv(out / 'profiles.tsv', sep='\t', float_format='%.5g')
    conditions = list(dict.fromkeys(groups.values()))
    order = sorted(wide.columns, key=lambda c: (conditions.index(groups[c]), c))
    facts = {'chrom': 'genome' if genome else chrom, 'chroms': wanted, 'samples': order,
             'bins': int(len(wide)), 'seconds': timer.seconds()}
    write_result(job, tables={'profiles': out / 'profiles.tsv'}, facts=facts)


if __name__ == '__main__':
    main()

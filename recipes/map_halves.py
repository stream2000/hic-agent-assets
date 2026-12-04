"""map_halves: one map's read pairs split at random into two halves, each balanced like the source (the one home of
the split: compartment_split_half calls halves() and reads its E1 and saddle on them).

Input: map (a cooler URI with read counts). Params: chroms, seed, weight.

Every cis pixel's count is thinned binomially with p = 1/2 (_split.split_cis, numpy PCG64 with `seed`): half 1 gets
the draw, half 2 the rest, so the two add up to the source pixel by pixel; trans is left out. Each half is ICE-balanced
cis-only into `weight` with the filter and convergence settings recorded on the source's weight column
(_split.split_balanced, as _maps.balance_like). Another seed is another split of the same reads.

Outputs: halves.tsv (one row per half: its label <sample>:half1 / :half2, the file it is in, its cis contacts and the
chromosomes whose balancing did not converge); by_chrom.tsv (per chromosome the source's and each half's cis
contacts). Files half1 and half2: the balanced halves (cooler), to be read as maps of their own (the samples' map
replaced by a half: select on half 1, read on half 2; a loop selected on <sample>:half1 is selected on neither
<sample>:half2 nor any other map)."""
import cooler
import pandas as pd

from _hic import Timer, read_job, select_chroms, write_result
from _split import split_balanced


def halves(clr, chroms, seed, folder, weight='weight', nproc=1):
    """([half1 path, half2 path], {chrom: {source, half1, half2}} cis contacts, {half: converged flags}, the balance
    settings): the two halves of `clr` under `folder`. Refused for a map with no `weight` column (stored normalized
    values cannot be split into read halves)."""
    if str(weight).upper() == 'NONE' or weight not in clr.bins().columns:
        raise ValueError(f'the halves split read counts and balance each half like the source weight; the map has no '
                         f'{weight!r} column (weight NONE reads stored values, which cannot be split into read halves)')
    return split_balanced(clr, chroms, int(seed), folder, weight=weight, nproc=int(nproc))


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    weight = str(p['weight'])
    chroms = select_chroms(clr, p['chroms'])
    paths, counts, converged, kw = halves(clr, chroms, p['seed'], out, weight=weight, nproc=job.get('nproc', 1))
    label = job.get('label') or 'map'       # the sample's label (a job file without one: map)
    rows = []
    for i, path in enumerate(paths, 1):
        half = cooler.Cooler(path)
        flags = converged.get(i) or []
        rows.append({'half': f'{label}:half{i}', 'file': f'half{i}',
                     'contacts': int(sum(c[f'half{i}'] for c in counts.values())),
                     'not_converged': ', '.join(c for c, ok in zip(half.chromnames, flags) if not ok and c in chroms)})
    pd.DataFrame(rows).to_csv(out / 'halves.tsv', sep='\t', index=False)
    pd.DataFrame([{'chrom': c, **v} for c, v in counts.items()]).to_csv(out / 'by_chrom.tsv', sep='\t', index=False)
    facts = {'chroms': chroms, 'seed': int(p['seed']), 'balance': kw, 'labels': [r['half'] for r in rows],
             'seconds': timer.seconds(),
             'tool': 'binomial thinning of cis pixels (numpy PCG64); each half cooler balance --cis-only with the source '
                     'filter settings'}
    write_result(job, tables={'halves': out / 'halves.tsv', 'by_chrom': out / 'by_chrom.tsv'},
                 files={'half1': paths[0], 'half2': paths[1]}, facts=facts)


if __name__ == '__main__':
    main()

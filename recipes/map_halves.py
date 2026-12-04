"""map_halves: one map's read pairs split at random into two halves, each balanced like the source (_split.halves,
which compartment_split_half calls too: the same seed gives the same halves byte for byte).

Input: map (a cooler URI with read counts). Params: chroms, seed, weight.

Every cis pixel's count is thinned binomially with p = 1/2 (_split.split_cis, numpy PCG64 with `seed`): half 1 gets
the draw, half 2 the rest, so the two add up to the source pixel by pixel; trans is left out. Each half is ICE-balanced
cis-only into `weight` with the filter and convergence settings recorded on the source's weight column
(_split.halves, as _maps.balance_like); a map with no weight column is refused. Another seed is another split.

The halves are labelled <sample>:half1@<split> and <sample>:half2@<split>: the split (8 hex of the seed, the
resolution and the chromosomes) names which draw a half comes from, so a selection on one half is told apart from a
reading on the other half of the same split (_selection.same_map) and not from a half of another split.

Outputs: halves.tsv (one row per half: its label, the file it is in, its cis contacts and the
chromosomes whose balancing did not converge); by_chrom.tsv (per chromosome the source's and each half's cis
contacts). Files half1 and half2: the balanced halves (cooler)."""
import hashlib
import json

import cooler
import pandas as pd

from _hic import Timer, read_job, select_chroms, write_result
from _split import halves


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    weight = str(p['weight'])
    chroms = select_chroms(clr, p['chroms'])
    paths, counts, converged, kw = halves(clr, chroms, p['seed'], out, weight=weight, nproc=job.get('nproc', 1))
    label = job.get('label') or 'map'       # the sample's label (a job file without one: map)
    split = hashlib.sha256(json.dumps({'seed': int(p['seed']), 'resolution': int(clr.binsize), 'chroms': list(chroms)})
                           .encode()).hexdigest()[:8]
    rows = []
    for i, path in enumerate(paths, 1):
        half = cooler.Cooler(path)
        flags = converged.get(i) or []
        rows.append({'half': f'{label}:half{i}@{split}', 'file': f'half{i}',
                     'contacts': int(sum(c[f'half{i}'] for c in counts.values())),
                     'not_converged': ', '.join(c for c, ok in zip(half.chromnames, flags) if not ok and c in chroms)})
    pd.DataFrame(rows).to_csv(out / 'halves.tsv', sep='\t', index=False)
    pd.DataFrame([{'chrom': c, **v} for c, v in counts.items()]).to_csv(out / 'by_chrom.tsv', sep='\t', index=False)
    facts = {'chroms': chroms, 'seed': int(p['seed']), 'split': split, 'balance': kw, 'labels': [r['half'] for r in rows],
             'seconds': timer.seconds(),
             'tool': 'binomial thinning of cis pixels (numpy PCG64); each half cooler balance --cis-only with the source '
                     'filter settings'}
    write_result(job, tables={'halves': out / 'halves.tsv', 'by_chrom': out / 'by_chrom.tsv'},
                 files={'half1': paths[0], 'half2': paths[1]}, facts=facts)


if __name__ == '__main__':
    main()

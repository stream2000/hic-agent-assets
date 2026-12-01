"""map_draw: one sample's map drawn per chromosome (cis) to given contact counts, then rebalanced, for an
equal-depth reading of a depth-sensitive measure.

Inputs: map (a cooler URI at the resolution the reading measure uses).
Params: targets ({chrom: cis contacts}, the lowest cis contacts of each chromosome among the compared maps; hicrun
computes them from map_depth), seed, weight (the source weight column whose balancing settings are reused).

Each chromosome's cis block is thinned binomially to targets[chrom] in expectation (cooltools sample, exact=False,
frac = target / source capped at 1, one numpy legacy stream seeded once: _maps.draw_cis, scope chromosome_cis); trans pixels and chromosomes without a target are left out. The drawn map is ICE-balanced on cis
into `weight` with the settings recorded on the source weight column (mad_max, min_nnz, ignore_diags, ...;
_maps.balance_like with cis_only), each chromosome's pixels held in memory (_split._in_memory_cis: cooler 0.9.3's
passes repeated, the same weights bit for bit; cooler reads them from disk at every pass, minutes on a thinned map). Basis: Yardimci et al. 2019 (Genome Biol 20:57,
match sequencing depth before comparing maps); one draw, seed 0, when compared depths differ.

Outputs: the drawn cooler (file `cool`) and draws.tsv (per chromosome: source, target, realized contacts)."""
import logging

import cooler
import pandas as pd

from _hic import Timer, read_job, weight_attrs, write_result
from _maps import balance_like, draw_cis
from _split import _in_memory_cis

# cooltools sample logs 'fallback to serial implementation' at INFO once per chromosome, which hid the job's own lines
logging.getLogger().setLevel(logging.WARNING)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    targets = {str(k): int(v) for k, v in (p.get('targets') or {}).items()}
    if not targets:
        raise ValueError('map_draw needs targets {chrom: cis contacts} (hicrun computes them for an equal-depth reading)')
    chroms = [c for c in clr.chromnames if c in targets]
    if not chroms:
        raise ValueError(f'none of the target chromosomes {sorted(targets)[:10]} is in the map ({list(clr.chromnames)[:10]})')
    path = out / 'drawn.cool'
    counts = draw_cis(clr, chroms, targets, int(p.get('seed', 0)), path, out / 'tmp')
    weight = str(p.get('weight') or 'weight')
    attrs = weight_attrs(clr, weight) if weight in clr.bins().columns else {}
    with _in_memory_cis():
        kw, converged = balance_like(path, attrs, 2000, cis_only=True)
    rows = [dict(chrom=c, seed=int(p.get('seed', 0)), **v) for c, v in counts.items()]
    pd.DataFrame(rows).to_csv(out / 'draws.tsv', sep='\t', index=False)
    notes = []
    if isinstance(converged, list) and not all(converged):
        notes.append(f'the cis rebalancing of the drawn map did not converge on {converged.count(False)} of '
                     f'{len(converged)} chromosomes')
    if weight not in clr.bins().columns:
        notes.append(f'the source map has no {weight!r} column; the drawn map was balanced with cooler defaults (cis)')
    facts = {'seed': int(p.get('seed', 0)), 'balance_params': kw, 'converged': converged,
             'source_contacts': int(sum(v['source'] for v in counts.values())),
             'realized_contacts': int(sum(v['realized'] for v in counts.values())), 'seconds': timer.seconds()}
    write_result(job, tables={'draws': out / 'draws.tsv'}, files={'cool': path}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

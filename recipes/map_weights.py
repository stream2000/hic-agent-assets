"""map_weights: one map's ICE weights checked and, when they cannot be read, recovered once, so every measure that reads
the map at this resolution reads the same recovered weights (hicrun runs it before the measure's own jobs).

Inputs: map (a cooler URI at the reading measure's resolution).
Params: resolution, weight (the ICE weight column the reading measure asks for), chroms (the chromosomes whose weights
must be usable: the reading measure's chroms), scope (stored | cis-only | genome-wide), fit (fit ICE in the scope
whatever is stored: balancing cis_ice or genome_ice).

The check is _hic.prepare_weights and the retries _hic.fit_weights (the one retry plan of the set; hic_to_cool balances a
converted map with it too). The measures only read the weights (_hic.read_weights):
1. stored weights with a positive finite value in `chroms` and every convergence flag true are used as they are (no
   copy, no file);
2. otherwise a copy of the layer is ICE-balanced: with the recorded settings (cooler defaults for the others); then
   genome-wide with the contigs outside the nuclear chromosomes masked (chrY, chrM, unplaced: cooler balance
   --blacklist) and up to 1000 iterations; then per chromosome (cooler balance --cis-only), until one converges with
   usable weights;
3. scope cis-only rebalances per chromosome whatever the stored scope (hicrun asks it for every compared map when one
   of them has only cis-only weights, so the maps share one balancing, and for balancing cis_ice); scope genome-wide
   rebalances genome-wide a weight fitted per chromosome (balancing genome_ice, or a reading of balanced trans
   contacts). A map with no weight column is fitted per chromosome under stored, genome-wide under genome-wide.
The recovered layer is written once (file `cool`, the weight column under its own name) and reused by every later job;
the facts give the scope read (`weight_scope`), the reason and every attempt."""
import shutil
from pathlib import Path

import cooler

from _hic import Timer, prepare_weights, read_job, select_chroms, weight_scope, write_result

DIVISIVE = ('KR', 'VC', 'SQRT_VC', 'VC_SQRT')


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    weight = str(p.get('weight') or 'weight')
    facts = {'weight': weight, 'resolution': int(clr.binsize), 'recovered': False}
    notes = []
    skip = (weight.upper() == 'NONE' or weight in DIVISIVE or weight.startswith('juicer_')
            or (weight not in clr.bins().columns and str(job.get('map_normalization', '')).upper() == 'NONE'))
    if skip:
        # not an ICE column (raw values, a Juicer vector, or values the registration says are already normalized)
        facts.update(checked=False, weight_scope=None, why='not an ICE weight column; read as stored')
        write_result(job, facts=facts, notes=notes)
        return
    chroms = select_chroms(clr, p.get('chroms') or 'autosomes')
    work = out / 'work'
    fixed, applied, bad, recovery, notes = prepare_weights(clr, weight, chroms, work, int(job.get('nproc', 1)),
                                                           scope=p.get('scope'), fit=bool(p.get('fit')))
    scope_read = weight_scope(fixed, applied)
    files = {}
    if recovery and recovery.get('used') and applied == weight:
        target = out / 'map.cool'
        Path(recovery['path']).replace(target)
        files['cool'] = target
        facts['recovered'] = True
        recovery = {k: v for k, v in recovery.items() if k != 'path'}
    shutil.rmtree(work, ignore_errors=True)
    facts.update(checked=True, chroms=chroms, weight_scope=scope_read,
                 nonconverged_chromosomes=bad, recovery=recovery, seconds=timer.seconds())
    write_result(job, files=files, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

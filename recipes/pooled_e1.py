"""compartment_baseline: the GC-phased E1 of one condition's pooled map (the fixed A/B baseline every sample is read
against).

Inputs: maps: [{label, path, group}] cooler URIs of the members at one resolution. References: gc, arms.
Params: as compartment_eigenvector (chroms, view, weight, n_eigs, axis, ignore_diags, clip_percentile), max_iters.

Pooling: the raw counts of the members are summed (a row-block merge over nproc processes for integer symmetric
coolers, hictk merge with one process, cooler.merge_coolers otherwise; members whose chromosome lists differ are pooled
over the chromosomes all of them have, limited to chroms, with a note; members of two or more conditions are first
thinned so every condition holds the cis contacts of the one with the fewest: _hic.pool_maps equal_groups) and the
sum is balanced again with the balancing parameters stored on the first member's weight column (cooler.balance_cooler:
mad_max, min_nnz, min_count, ignore_diags, cis_only, tol), as `cooler balance` would. With one member its own map and
weights are used. Cooler balance's x0 starts from the geometric mean of converged weights in the same scope
on the unrescaled ICE scale. Uncovered bins start at one and Cooler applies the pooled map's usual bin filters.
ICE reads an uncompressed working copy (cis pixels only for cis-only ICE, which Cooler would otherwise read and mask
on every pass); the weights are the same, and the output cooler contains every pooled pixel. Then the eigenvector is computed as for one sample.

Outputs: reference.tsv (chrom start end E1 E1_raw.. GC), pooled.cool (the pooled, balanced map), summary.tsv."""
import json

import cooler
import pandas as pd

from _compartment import _summary, axis_table, eigenvector
from _hic import Timer, chromosome_parts, pool_maps, prepare_weights, read_job, select_chroms, write_result


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    members = job['inputs']['maps']
    if not members:
        raise ValueError('compartment_baseline needs at least one map (samples=...)')
    uri, balance, notes = pool_maps(members, out / 'pooled.cool', p['weight'], int(p['max_iters']),
                                    nproc=int(job.get('nproc', 1)), initialize_from_members=True, chroms=p['chroms'],
                                    equal_groups=True)
    if balance['pooled']:
        if p['weight'] != 'weight':
            notes.append(f'the members are read with {p["weight"]!r}, but the pooled map is ICE-balanced into "weight"')
        p['weight'] = 'weight'
    clr = cooler.Cooler(uri)
    chroms = select_chroms(clr, p['chroms'])
    clr, p['weight'], bad, recovery, weight_notes = prepare_weights(
        clr, p['weight'], chroms, job.get('tmp', out), job.get('nproc', 1), recover=not balance['pooled'])
    table, facts, e_notes, _ = eigenvector(clr, p, job['references'], job['inputs'].get('genes'), bad_chroms=bad)
    facts.update(weight_used=p['weight'], weight_recovery=recovery)
    # the conditions pooled, on the track itself: a job reading it is bound this file alone (compartment_strength
    # names its grouping from it)
    table['pooled_conditions'] = ' | '.join(sorted({str(m.get('group') or '') for m in members} - {''}))
    table.to_csv(out / 'reference.tsv', sep='\t', index=False, float_format='%.10g')
    raw = [f'E{i + 1}' for i in range(int(p['n_eigs']))]
    axis_table(facts['regions'], raw).to_csv(out / 'axes.tsv', sep='\t', index=False, float_format='%.6g')
    parts = chromosome_parts(chroms, map_names=clr.chromnames) or {'all selected contigs': chroms}
    summaries = []
    for name, members in parts.items():
        one = table[table.chrom.isin(members)]
        by_region = [r for r in facts['regions'] if r['chrom'] in members]
        summaries.append({'part': name, 'chroms': ', '.join(members),
                          **_summary(one, by_region),
                          'regions_opposite_on_check_track': sum(r.get('check_rho', 0) < 0 for r in by_region),
                          'E1_min': one.E1.min(), 'E1_max': one.E1.max(), 'members': len(job['inputs']['maps']),
                          'pooled_contacts': int(clr.info.get('sum', 0))})
    pd.DataFrame(summaries[:1]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(summaries).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.6g')
    (out / 'balance.json').write_text(json.dumps(balance, indent=1, default=str))
    facts.update({'pooling': balance, 'seconds': timer.seconds()})
    files = {'pooled_map': out / 'pooled.cool'} if balance['pooled'] else {}
    write_result(job, tables={'reference': out / 'reference.tsv', 'axes': out / 'axes.tsv', 'summary': out / 'summary.tsv', 'parts': out / 'parts.tsv'}, files=files,
                 facts=facts, notes=weight_notes + notes + e_notes)


if __name__ == '__main__':
    main()

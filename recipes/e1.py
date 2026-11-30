"""compartment_eigenvector: cis eigenvectors of one map, per chromosome arm, phased by GC (cooltools.eigs_cis).

Inputs: map (cooler URI at one resolution); genes and peaks optional (orientation gene_density / peaks). References: gc (GC per bin table), arms (assembly arms table; whole
chromosomes when the assembly has none). Params: chroms, view (arms|chrom), weight (NONE = the stored values; the default also reads them when the map has
no weight column and the job's map_normalization, from the registration, is NONE), n_eigs, axis (E1|genes|gc; genes = per region the vector that follows genes per bin best, signed by gene density; needs a gene table),
ignore_diags (None = the map's balancing value), clip_percentile.

Outputs: e1.tsv (chrom start end E1 E1_raw E2_raw E3_raw GC; E1 = the chosen axis, A = positive = gene-rich under axis genes, else by the orientation track) and
summary.tsv (one row). The facts give, per region, every leading vector's Spearman rho with GC."""
import cooler
import pandas as pd

from _compartment import axis_table, eigenvector
from _hic import Timer, prepare_weights, read_job, select_chroms, weight_scope, write_result


def main():
    job, out = read_job()
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    p = dict(job['params'])
    chroms = select_chroms(clr, p['chroms'])
    stored = str(p['weight']).upper() == 'NONE'
    if not stored and p['weight'] not in clr.bins().columns and str(job.get('map_normalization', '')).upper() == 'NONE':
        # the registration says the stored values are already normalized (map_normalization NONE): read them as they
        # are instead of balancing them again
        stored = True
        p['weight'] = 'NONE'
        weight_notes = [f"The map has no {job['params']['weight']!r} column and its registration says the stored values "
                        'are already normalized (map_normalization NONE): E1 is computed on the stored values, not '
                        'rebalanced.']
    if stored:
        p['weight'], bad, recovery = 'NONE', [], None
        if str(job['params']['weight']).upper() == 'NONE':
            weight_notes = ['weight NONE: E1 is computed on the stored pixel values as they are (no balancing).']
    else:
        clr, p['weight'], bad, recovery, weight_notes = prepare_weights(
            clr, p['weight'], chroms, job.get('tmp', out), job.get('nproc', 1), scope=p.get('balance_scope'))
    table, facts, notes, summary = eigenvector(clr, p, job['references'], job['inputs'].get('genes'), bad_chroms=bad,
                                                 peaks_path=job['inputs'].get('peaks'))
    facts.update(weight_used=p['weight'], weight_recovery=recovery,
                 weight_scope=None if stored else weight_scope(clr, p['weight']))
    table.to_csv(out / 'e1.tsv', sep='\t', index=False, float_format='%.10g')
    raw = [f'E{i + 1}' for i in range(int(p['n_eigs']))]
    axis_table(table, facts['regions'], raw).to_csv(out / 'axes.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    facts['seconds'] = timer.seconds()
    write_result(job, tables={'e1': out / 'e1.tsv', 'axes': out / 'axes.tsv', 'summary': out / 'summary.tsv'}, facts=facts, notes=weight_notes + notes)


if __name__ == '__main__':
    main()

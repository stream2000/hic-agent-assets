"""compartment_eigenvector: cis eigenvectors of one map, per chromosome (or arm, view=arms), phased by GC: of the O/E - 1
of each region (cooltools cis_eig, the eigs_cis routine) or, with matrix=pearson, of the Pearson r between its O/E rows.

Inputs: map (cooler URI at one resolution); genes and peaks optional (orientation gene_density / peaks). References: gc (GC per bin table), arms (assembly arms table; whole
chromosomes when the assembly has none). Params: chroms, view (arms|chrom), weight (NONE = the stored values; the default also reads them when the map has
no weight column and the job's map_normalization, from the registration, is NONE), n_eigs, axis (E1|genes|gc|trans|reference; genes = per region the vector that follows genes per bin best, signed by gene density; needs a gene table;
trans = the vector that follows the genome-wide trans eigenvector best, signed by it; reference = the vector with the
largest Pearson r with reference_track, signed by it), trans_anchor (the trans eigenvector computed and its rho with
every vector written, also under another axis), reference_column, one_sided_share, ignore_diags (None = the map's
balancing value), clip_percentile. Input reference_track (optional): a table chrom/start/end/<reference_column>, as a
compartment_baseline or compartment_eigenvector e1 table.

Outputs: e1.tsv (chrom start end E1 E1_raw E2_raw E3_raw GC; E1 = the chosen axis, A = positive = gene-rich under axis genes, else by the orientation track) and
summary.tsv (one row). The facts give, per region, every leading vector's Spearman rho with GC."""
import cooler
import numpy as np
import pandas as pd

from _compartment import axis_table, eigenvector, trans_eigenvector
from _hic import Timer, _bare, prepare_weights, read_job, select_chroms, weight_scope, write_result


def reference_values(path, column, bins):
    """The reference track on the map's bins (chrom, start, end matched; chromosome names with or without chr): a
    table chrom/start/end/value for the anchors of eigenvector."""
    ref = pd.read_csv(path, sep='\t')
    if column not in ref:
        raise ValueError(f'reference_track has no column {column!r} (columns: {list(ref.columns)}); give '
                         'reference_column=')
    by_bare = {_bare(c): c for c in bins.chrom.astype(str).unique()}
    ref = ref.assign(chrom=[by_bare.get(_bare(c), str(c)) for c in ref.chrom.astype(str)])
    out = bins[['chrom', 'start', 'end']].assign(chrom=bins.chrom.astype(str)).merge(
        ref[['chrom', 'start', 'end', column]].rename(columns={column: 'value'}), on=['chrom', 'start', 'end'],
        how='left')
    if not np.isfinite(out.value.to_numpy(float)).any():
        raise ValueError('reference_track has no value on the bins of this map (another resolution or assembly?): give '
                         'a table at the map\'s bin size')
    return out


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
    anchors, anchor_facts = {}, {}
    if p.get('trans_anchor') or p['axis'] == 'trans':
        track, info = trans_eigenvector(clr, chroms, None if p['weight'] == 'NONE' else p['weight'], int(p['n_eigs']))
        anchor_facts['trans'] = info
        if track is not None:
            anchors['trans'] = track
    if job['inputs'].get('reference_track'):
        bins = clr.bins()[:][['chrom', 'start', 'end']]
        anchors['reference'] = reference_values(job['inputs']['reference_track'], p.get('reference_column') or 'E1',
                                                bins[bins.chrom.astype(str).isin(chroms)])
        anchor_facts['reference'] = {'column': p.get('reference_column') or 'E1'}
    elif p['axis'] == 'reference':
        raise ValueError('axis=reference chooses each region\'s vector by a reference track: give reference_track= (a '
                         'compartment_baseline result, or a table chrom/start/end/E1 at this bin size)')
    table, facts, notes, summary = eigenvector(clr, p, job['references'], job['inputs'].get('genes'), bad_chroms=bad,
                                                 peaks_path=job['inputs'].get('peaks'), anchors=anchors)
    if anchor_facts:
        facts['anchor_tracks'] = anchor_facts
    facts.update(weight_used=p['weight'], weight_recovery=recovery,
                 weight_scope=None if stored else weight_scope(clr, p['weight']))
    table.to_csv(out / 'e1.tsv', sep='\t', index=False, float_format='%.10g')
    raw = [f'E{i + 1}' for i in range(int(p['n_eigs']))]
    axis_table(facts['regions'], raw).to_csv(out / 'axes.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    facts['seconds'] = timer.seconds()
    write_result(job, tables={'e1': out / 'e1.tsv', 'axes': out / 'axes.tsv', 'summary': out / 'summary.tsv'}, facts=facts, notes=weight_notes + notes)


if __name__ == '__main__':
    main()

"""compartment_call with method=juicer_eigenvector: Juicer's own `eigenvector -p <norm>` on the .hic, run in the CustardPy image.

This is the producer of the 2023 paper's saved PC1 files (manuscript JuicerResults_merged_20210517/makeEigen.sh:40, with
eigen.sh:19 setting norm=VC_SQRT):
    juicer_tools eigenvector -p <norm> <hic> <chrN> BP <res> <out>
one call per whole chromosome, on the .hic itself (no dump, no dense matrix, no h1d). The command is the manuscript's;
the JVM flags differ only in the heap and the thread count (registration `container.commands`). The vector is written
as the manuscript wrote it, six decimals (fixEigendir.py: np.savetxt fmt %0.6f), so the archived vectors are a byte-level
fixture (tests/core/engine/test_juicer_eigenvector.py).

The sign. Juicer's own sign is arbitrary (5 of the 10 vectors compared flipped). The manuscript phased with
fixEigendir.py (Pearson with the refFlat gene count per bin); this library's one rule is Spearman with GC (or gene
density). On the 10 vectors the two were compared on (chr13 and chr19-22 of two lab merged maps) and on
13 chromosomes of one of them (chr7, chr8, chr13-22, X) the two rules give the same sign, so the library rule is kept and the manuscript's
phasing script is not run (the check is in the operator's `reference:` registration).

Reads a .hic only: a Juicer dense matrix is the output of the dump that this program does not take, and a cooler has no
Juicer normalization vectors. Both are refused with the way on (use method=custardpy_juicer for dense matrices, or
cooltools for a cooler).
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import _juicer, custardpy_pc1
from ._common import COORDS, one, outputs, write_table
from ._limits import DataUnavailable
from .eigs_cis import AXIS_RULES, ORIENTATION_TRACKS, orientation_mode, phase_juicer, phasing_track

METHOD = 'juicer_eigenvector'
DECIMALS = 6       # fixEigendir.py writes np.savetxt(..., fmt="%0.6f")


def pick_source(inputs, params):
    """The .hic Source, or the reason this method cannot read the input."""
    for matrix in inputs.get('matrix') or []:
        fmt = _juicer.format_of(matrix)
        if fmt != _juicer.HIC:
            raise ValueError(
                f"method={METHOD} runs Juicer's eigenvector on a .hic; the matrix of {matrix.facts.get('sample')} is "
                f"{'a cooler/mcool' if fmt == 'cooler' else fmt} (a known gap: this method reads .hic only). Use "
                "method=custardpy_juicer for registered Juicer dense matrices, or method=cooltools for a cooler/mcool")
    source = custardpy_pc1.pick_inputs(inputs, {**params, 'axis': 'E1'})
    if source.kind != 'hic':
        raise ValueError(f'method={METHOD} reads a .hic; this step has none bound')
    return source


def _one_chromosome(ctx, source, chrom, length):
    resolution = source.resolution
    base = ctx.tmp / 'eigenvector' / chrom
    base.mkdir(parents=True, exist_ok=True)
    out = base / 'eigenvector.txt'
    fields = dict(hic=source.obj.path, normalization=source.norm, resolution=resolution, chrom=chrom, out=out)
    log, command = ctx.container.run('eigenvector', fields, read=[source.obj.path], log_name=f'eigenvector.{chrom}')
    text = log.read_text(errors='replace')
    if 'java.lang.OutOfMemoryError' in text:
        raise ctx.container.error(f'eigenvector of {chrom} ran out of Java heap (OutOfMemoryError in the log)', log)
    if not out.exists() or out.stat().st_size == 0:
        raise ctx.container.error(
            f'juicer_tools eigenvector wrote no vector for {chrom} at {resolution} bp with {source.norm} (it exits 0 and '
            'leaves an empty file when it declines to run, for example a bin size below its limit without -p)', log)
    score = np.loadtxt(out, ndmin=1)
    starts = np.arange(0, length, resolution)
    if len(score) != len(starts):
        raise ValueError(f'Juicer eigenvector of {chrom} has {len(score)} bins, not the {len(starts)} bins of {length} bp at '
                         f'{resolution} bp')
    out.unlink()
    table = pd.DataFrame({'chrom': chrom, 'start': starts.astype(np.int32),
                          'end': np.minimum(starts + resolution, length).astype(np.int32),
                          'E1': np.round(score, DECIMALS)})
    return table, command


def compute(ctx, source, view, sizes, n_eigs):
    """The unsigned PC1 of every region of the view (chrom, start, end, E1.., E2.. empty) as Juicer wrote it to six
    decimals, and the command as run in the image. Chromosomes run side by side up to the job's grant (ctx.job_cores,
    else four), largest first, as custardpy_pc1 does."""
    chroms = list(view.chrom)
    workers = max(1, min(ctx.nproc, ctx.job_cores or 4, len(chroms)))
    order = sorted(chroms, key=sizes.__getitem__, reverse=True)
    with ThreadPoolExecutor(workers) as pool:
        done = dict(zip(order, pool.map(lambda c: _one_chromosome(ctx, source, c, sizes[c]), order)))
    track = pd.concat([done[c][0] for c in chroms], ignore_index=True)
    track['chrom'] = pd.Categorical(track.chrom.astype(str), categories=list(sizes), ordered=True)
    for i in range(1, n_eigs):
        track[f'E{i + 1}'] = np.nan
    command = {'eigenvector': done[chroms[0]][1]}
    return track[COORDS + [f'E{i + 1}' for i in range(n_eigs)]], command


def run(ctx, inputs, params):
    source = pick_source(inputs, params)
    obj, resolution, norm = source.obj, source.resolution, source.norm
    view, sizes = custardpy_pc1.view_of(obj, params)
    track, commands = compute(ctx, source, view, sizes, params['n_eigs'])
    phase, phase_source = phasing_track(ctx, obj, resolution, track, params, inputs)
    correlations = phase_juicer(track, phase, view)
    orientation_track = orientation_mode(params)
    if orientation_track == 'registered_signal':
        raise ValueError('Choose cooltools or custardpy_juicer to orient E1 using a registered signal track')
    basis = ORIENTATION_TRACKS[orientation_track]
    provenance = dict(
        image=ctx.container.registration, normalization=norm, resolution=resolution, input='hic', hic=obj.object_id,
        commands={name: line for name, line in ctx.container.commands.items() if name in commands},
        written_as='six decimals, as manuscript fixEigendir.py writes them',
        sign_option=f'none: Juicer\'s sign is arbitrary; set by Spearman ρ with {basis} after the call')
    settings = {
        'e1_source': f"Juicer eigenvector (-p {norm}) on the .hic of sample {obj.facts['sample']} (not a cooler)",
        'axis_rule': 'axis=E1: PC1 from juicer_tools eigenvector, the only eigenvector it writes; E2 and E3 are empty',
        'juicer normalization': f'{norm} on {resolution} bp bins (juicer_tools eigenvector -p {norm})',
        'phasing_scope': f"per chromosome (view=chrom): {len(view)} regions, each oriented on its own: {','.join(map(str, view.name))}",
        'phasing_track_source': phase_source}
    track = track.loc[track.chrom.isin(view.chrom), COORDS + [f'E{i + 1}' for i in range(params['n_eigs'])]]
    facts = dict(sample=obj.facts['sample'], bin_size_bp=int(resolution), source_hic=obj.object_id,
                 source_matrix=(inputs['matrix'][0].object_id if inputs.get('matrix') else None),
                 members=obj.facts.get('members', [obj.facts['sample']]), orientation_basis='GC',
                 correlation_metric='spearman', axis_candidates=1,
                 orientation=dict(rule=(f'E1 holds {AXIS_RULES["E1"]}. It is signed for positive Spearman ρ '
                                        f'with {basis} in each region. Positive E1 = A.'),
                                  reason='A compartments are GC- and gene-rich',
                                  aligned=f'every sample uses the same {basis} track',
                                  oriented_regions={name: (v['E1'] is not None and v['E1'] > 0)
                                                    for name, v in correlations.items()}),
                 regions={'view': params['view'], 'regions': view.values.tolist()},
                 eigvec_index={str(name): 1 for name in view.name}, random_seed=None, gc_correlation=correlations,
                 juicer_eigenvector=provenance, method=METHOD, axis='E1')
    if orientation_track != 'gc':
        genes = one(inputs, 'genes')
        facts.update(orientation_basis='gene_density', orientation_track=orientation_track,
                     orientation_genes={'object_id': genes.object_id, 'sample': genes.facts.get('sample')},
                     gene_density_correlation=facts.pop('gc_correlation'))
    effective = {**({'axis': 'E1'} if params.get('axis', 'E1') != 'E1' else {}),
                 **({'normalization': norm} if norm != params.get('normalization') else {})}
    files = {'track': write_table(ctx, 'pc1.parquet', track, facts)}
    stats_unused = {
        'backend': f'method={METHOD} runs Juicer eigenvector on the .hic and reads no cooler or product',
        'weight': 'the normalization is the Juicer one (normalization), not a cooler weight column',
        'clip_percentile': 'Juicer eigenvector has its own steps (O/E, Pearson, first eigenvector); no clipping',
        'seed': 'Juicer eigenvector is deterministic at the six decimals it is written to'}
    return outputs(files, facts={'track': facts},
                   stats={'n_bins': len(track), 'n_e2_stronger_regions': 0, 'n_axis_switched_regions': 0,
                          'settings': settings, 'unused_params': stats_unused, 'container_commands': commands,
                          **({'effective_params': effective} if effective else {})})

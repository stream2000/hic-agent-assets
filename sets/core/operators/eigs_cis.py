"""Cold-record GC-phased eigenvectors; the same primitive for samples and reference."""
import hashlib
from pathlib import Path

import bioframe
import cooler
import cooltools
import numpy as np
import pandas as pd
import scipy.sparse.linalg
from scipy.stats import spearmanr
from cooltools.lib.common import align_track_with_cooler
from threadpoolctl import threadpool_limits
from ._limits import DataUnavailable
from ._common import (COORDS, align_chromosomes, balance_scope, one, outputs, read_table, require_bin_matches,
                      require_shared_chroms, short_of, write_table)
from .overview_science import diagonal_mask, gc, view_for
from . import _juicer, custardpy_pc1
from .bin_signal import signal_means, signal_table


def _spearman(x, y):
    """Spearman rho on finite pairs, as in cooltools 0.7.0 eigs_cis."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pairs = np.isfinite(x) & np.isfinite(y)
    x, y = x[pairs], y[pairs]
    if len(x) >= 2 and np.min(x) != np.max(x) and np.min(y) != np.max(y):
        return float(spearmanr(y, x).statistic)
    return None


def _in_region(frame, region):
    return frame.chrom.eq(region.chrom) & frame.start.lt(region.end) & frame.end.gt(region.start)


def gc_correlations(track, phase, view):
    """Spearman correlations on the finite coordinate pairs actually returned."""
    aligned = align_chromosomes(track, phase)
    frame = track.assign(chrom=track.chrom.astype(str)).merge(aligned, on=COORDS)
    require_bin_matches(track, phase, len(frame), 'phasing track')
    correlations = {}
    for region in view.itertuples(index=False):
        rows = frame.loc[_in_region(frame, region)]
        correlations[str(region.name)] = {name: _spearman(rows[name], rows.GC) if name in rows else None
                                          for name in ('E1', 'E2')}
    return correlations


E1_ON_MISMATCH = ('withhold', 'keep')


# The orientation track: the internal phasing frame holds its value in column GC whichever track it is (the column the
# rules below and cooltools eigs_cis phasing_track read); only the names said to the reader differ.
ORIENTATION_TRACKS = {'gc': 'GC', 'gene_density': 'gene density', 'registered_signal': 'registered signal'}


def orientation_mode(params):
    mode = params.get('orientation_track', 'assembly_gc')
    return 'gc' if mode == 'assembly_gc' else mode


def signal_identity(obj):
    return {'name': obj.facts.get('external_set') or obj.object_id, 'object_id': obj.object_id,
            'content_hash': obj.facts.get('content_hash')}


def withhold_e1(track, view, correlations, mode):
    """Leave out regions with nonpositive Spearman rho on a supplied E1 track."""
    if mode not in E1_ON_MISMATCH:
        raise ValueError(f"e1_on_mismatch must be one of {', '.join(E1_ON_MISMATCH)}, got {mode!r}")
    withheld = {}
    if mode == 'withhold':
        track = track.copy()
        for region in view.itertuples(index=False):
            name = str(region.name)
            rho = correlations[name]['E1']
            # library choice: no field source found (cooltools flips instead); only the lab-archive compartment_external_track calls withhold; the rho is kept in e1_withheld [A122]
            if rho is not None and rho <= 0:
                track.loc[_in_region(track, region), 'E1'] = np.nan
                withheld[name] = dict(r_e1_gc=rho, reason='Supplied E1 has nonpositive Spearman ρ with GC')
    return track, withheld


METHODS = ('cooltools', 'custardpy_juicer')
AXES = ('E1', 'spearmanr', 'gc', 'e1_unless_off_axis')
AXIS_RULES = {
    'spearmanr': 'the leading vector in cooltools sort_metric=spearmanr order',
    'E1': 'the first eigenvector in cooltools eigs_cis order',
    'gc': 'the eigenvector with the largest absolute Spearman ρ with the orientation track',
    'e1_unless_off_axis': ('the first eigenvector in cooltools eigs_cis order, unless its absolute Spearman ρ with the orientation '
                           'track is below the floor (axis_floor) or another eigenvector dominates it (its absolute ρ is at least '
                           'axis_dominance times E1\'s), and that eigenvector beats E1 by at least the margin (axis_margin)'),
}
# Reproduction parameters for the former default, set on one pilot pig time course.
AXIS_FLOOR = 0.1
AXIS_MARGIN = 0.1
# the dominance clause (a library choice, stated on the operator): an E1 above the floor is still off-axis when another vector
# correlates with the orientation track at least this many times as strongly and clears it by the margin. 2 separates the fetal
# pig rows that must stay on E1 (largest ratio 1.54: 0.341 over 0.222) from the rows that must not (3.3 to 4.6)
AXIS_DOMINANCE = 2.0


def choose_axis(abs_rho, axis, floor=AXIS_FLOOR, margin=AXIS_MARGIN, dominance=AXIS_DOMINANCE):
    """(index of the vector taken, reason) from the absolute Spearman rho of the vectors in eigenvalue order.

    E1: always the first. gc: the largest |rho| (ties and undefined values as cooltools _phase_eigs sorts them).
    e1_unless_off_axis: the first unless another vector has |rho_k| - |rho_1| >= margin and either |rho_1| < floor (E1 off
    axis) or |rho_k| >= dominance x |rho_1| (E1 dominated); then the largest of those. An undefined |rho_1| keeps E1."""
    if axis == 'E1':
        return 0, 'first_in_eigenvalue_order'
    if axis in ('gc', 'spearmanr'):
        best = int(np.argsort(-abs_rho)[0])
        return best, ('e1_strongest' if best == 0 else 'strongest_rho')
    first = abs_rho[0]
    if not np.isfinite(first):
        return 0, 'e1_not_evaluable'
    # library choice: cooltools 0.7.0 eigs_cis keeps E1 in eigenvalue order (sort_metric=None); the off-axis rule (floor, margin, dominance) has no field source; RULES R19 (owner, step 4) makes E1 the default with E1-E3 rho beside [A120]
    clear = [(abs_rho[k], k) for k in range(1, len(abs_rho)) if np.isfinite(abs_rho[k]) and abs_rho[k] - first >= margin]
    if first >= floor:
        dominant = [pair for pair in clear if pair[0] >= dominance * first]
        if not dominant:
            return 0, 'e1_on_axis'
        return max(dominant, key=lambda pair: (pair[0], -pair[1]))[1], 'e1_dominated_taken'
    if not clear:
        return 0, 'e1_off_axis_kept'
    return max(clear, key=lambda pair: (pair[0], -pair[1]))[1], 'e1_off_axis_taken'


def axis_note(reason, abs_rho, best, floor=AXIS_FLOOR, margin=AXIS_MARGIN, dominance=AXIS_DOMINANCE):
    """The sentence for a region whose axis the rule did not simply leave at E1, or None."""
    first, taken = abs_rho[0], abs_rho[best]
    if reason == 'strongest_rho':
        return f'axis E{best + 1} taken: its |rho| {taken:.3g} is the strongest (E1 {first:.3g})'
    if reason == 'e1_off_axis_taken':
        return f'axis E{best + 1} taken: E1 |rho| {first:.3g} < floor {floor:g} (E{best + 1} {taken:.3g}, margin {margin:g})'
    if reason == 'e1_dominated_taken':
        return (f'axis E{best + 1} taken: E1 |rho| {first:.3g} is dominated by E{best + 1} {taken:.3g} '
                f'(at least {dominance:g} times E1 and {margin:g} above it)')
    if reason == 'e1_off_axis_kept':
        return (f'axis E1 kept although E1 |rho| {first:.3g} < floor {floor:g}: no other vector is above it by the margin '
                f'{margin:g}')
    return None


def gc_axis(vectors, phase_values, axis, floor=AXIS_FLOOR, margin=AXIS_MARGIN, dominance=AXIS_DOMINANCE):
    """Phase and select one region of row-oriented eigenvectors as cooltools 0.7.0 does.

    Returns the order (the vector taken swaps places with the first), the phased vectors in that order, the chosen-order
    correlations (E1 = the vector taken, E2 = the next in the swapped order), and the choice record: the |rho| of every
    vector by its own eigenvalue rank, the index taken, the reason and the sentence for a region that was not simply E1."""
    rho = np.array([_spearman(vector, phase_values) for vector in vectors], dtype=float)
    abs_rho = np.abs(rho)
    best, reason = choose_axis(abs_rho, axis, floor, margin, dominance)
    order = np.arange(len(vectors))
    if axis == 'spearmanr':
        order = np.argsort(-abs_rho)
    else:
        order[[0, best]] = order[[best, 0]]
    phased = vectors * np.where(rho == 0, 1, np.sign(rho))[:, None]
    correlations = {f'E{i + 1}': _spearman(phased[j], phase_values) for i, j in enumerate(order[:2])}
    correlations['n'] = int(np.count_nonzero(np.isfinite(vectors[best]) & np.isfinite(phase_values)))
    choice = dict(chosen=best + 1, reason=reason,
                  abs_rho={f'E{i + 1}': float(r) if np.isfinite(r) else None for i, r in enumerate(abs_rho)},
                  note=axis_note(reason, abs_rho, best, floor, margin, dominance))
    return order, phased[order], correlations, choice


def phase_juicer(track, phase, view):
    """Phase the sole vector returned by h1d, preserving its bin coordinates and missingness."""
    aligned = align_chromosomes(track, phase)
    matched = track[COORDS].assign(chrom=track.chrom.astype(str)).merge(
        aligned, on=COORDS, how='left', indicator=True, validate='many_to_one')
    require_bin_matches(track, phase, matched._merge.eq('both').any(), 'phasing track')
    values = matched.GC.to_numpy()
    correlations = {}
    for region in view.itertuples(index=False):
        mask = _in_region(track, region).to_numpy()
        vector = track.loc[mask, 'E1'].to_numpy()
        rho = _spearman(vector, values[mask])
        # source: cooltools 0.7.0 _phase_eigs flips each eigenvector by the sign of its Spearman rho with the phasing track; the same rule for the Juicer vector [A121]
        if rho is not None and rho < 0:
            vector = -vector
            track.loc[mask, 'E1'] = vector
        correlations[str(region.name)] = {'E1': _spearman(vector, values[mask]), 'E2': None,
                                         'n': int(np.count_nonzero(np.isfinite(vector) & np.isfinite(values[mask])))}
    return correlations


def matrix_source(facts):
    """Which map an E1 comes from: a sample's own matrix, or a merged map and its members."""
    members = facts.get('members') or [facts['sample']]
    if members == [facts['sample']]:
        return f"the matrix of sample {facts['sample']} itself"
    return f"pooled map {facts['sample']} (members {', '.join(members)})"


def gc_table_text(ctx, assembly, size):
    """The phasing track named by file name and content, not by path: the text goes into delivered parameter tables,
    whose object ids must not change with where the asset set or reference files sit (pitfalls/runs.md 5.3)."""
    registered = ctx.references[assembly]
    table = registered['gc'][size] if size in registered['gc'] else registered['gc'][str(size)]
    digest = hashlib.sha256(Path(table).read_bytes()).hexdigest()
    computed = registered.get('computed_gc', {})
    if method := computed.get(size, computed.get(str(size))):
        return (f"GC content: the {size} bp bin GC table for assembly {assembly} computed using {method} "
                f"(sha256 {digest[:12]})")
    return (f"GC content: the {size} bp bin GC table {Path(table).name} registered for assembly {assembly} (sha256 {digest[:12]})"
            + (f", computed from the genome sequence {Path(registered['fasta']).name}" if 'fasta' in registered else ''))


def gene_density(genes, bins):
    """orientation_track=gene_density: the phasing frame (COORDS + GC, the column holding the phasing value) whose value
    is the number of genes of the gene annotation whose transcription start site (start of a + gene, end - 1 of a -
    gene, 0-based) falls in each bin; a bin with none counts 0. One row of the table is one gene. Refuses a gene
    without a + or - strand (no TSS) and an annotation that shares no chromosome name with the map."""
    frame = read_table(genes.path)[0]
    side = Path(genes.path).parent / 'annotations.parquet'
    if side.exists():
        # the importer keeps the BED columns after the coordinates (strand, gene_id ...) beside them, as
        # gene_compartment_class reads them
        extra = read_table(side)[0]
        frame = pd.concat([frame.reset_index(drop=True),
                           extra.drop(columns=[c for c in extra if c in frame]).reset_index(drop=True)], axis=1)
    name = genes.facts.get('sample') or genes.object_id
    if 'strand' not in frame or not frame.strand.isin(['+', '-']).all():
        n = int((~frame.get('strand', pd.Series(index=frame.index, dtype=object)).isin(['+', '-'])).sum())
        raise ValueError(f'gene annotation {name}: {n} genes without a + or - strand; the transcription start site '
                         'that places a gene in a bin needs the strand')
    frame = frame.assign(chrom=frame.chrom.astype(str))
    bins = bins[COORDS].reset_index(drop=True).assign(chrom=lambda b: b.chrom.astype(str))
    require_shared_chroms(frame, bins, f'gene annotation {name}', 'the Hi-C bins')
    tss = np.where(frame.strand.eq('+'), frame.start.to_numpy('int64'), frame.end.to_numpy('int64') - 1)
    counts = np.zeros(len(bins))
    for chrom, part in bins.groupby('chrom', sort=False):
        at = tss[frame.chrom.to_numpy() == chrom]
        starts, ends = part.start.to_numpy('int64'), part.end.to_numpy('int64')
        order = np.argsort(starts)
        k = np.searchsorted(starts[order], at, side='right') - 1
        ok = (k >= 0) & (at < ends[order][np.maximum(k, 0)])
        np.add.at(counts, part.index.to_numpy()[order][k[ok]], 1)
    return bins.assign(GC=counts)


def gene_table_text(genes):
    """The gene annotation named by object and content, not by path (as gc_table_text)."""
    digest = hashlib.sha256(Path(genes.path).read_bytes()).hexdigest()
    return (f"gene density: genes per bin, by transcription start site, of the registered gene annotation "
            f"{genes.facts.get('sample') or genes.object_id} (object {genes.object_id}, sha256 {digest[:12]})")


def other_track(ctx, obj, size, bins, used, inputs):
    """(the phasing frame of the track that did NOT orient E1, its name, None) or (None, name, why it could not be made):
    GC when gene density oriented, gene density when GC did. It never raises: the second track only judges whether the
    orientation agrees, so a missing annotation or table is a stated reason in the table, not a stopped step."""
    name = 'gene_density' if used == 'gc' else 'gc'
    try:
        if name == 'gc':
            return gc(ctx, obj, size)[COORDS + ['GC']], name, None
        genes = inputs.get('genes') or []
        if len(genes) != 1:
            return None, name, ('no gene annotation is bound to this call, so the orientation was not compared with gene density'
                                if not genes else f'{len(genes)} gene annotations are bound; gene density needs exactly one')
        return gene_density(genes[0], bins), name, None
    except (ValueError, KeyError, DataUnavailable, FileNotFoundError) as exc:
        return None, name, f'the {ORIENTATION_TRACKS[name]} track could not be made on these bins: {exc}'


def orientation_agreement(track, view, used, used_rho, companion, name, why, not_computed, n_bins, min_n):
    """{region: row} of the agreement of E1 as it was written: its Spearman rho with each track, whether they agree in sign
    (rho > 0 with both: the orientation is the same whichever track is used), and for a region with no eigenvector the
    bins that had data, the fewest cooltools needs (`min_n`, None when the method has no such rule) and the reason in
    words. One row per view region, never a skipped one."""
    other = {}
    if companion is not None:
        try:
            other = gc_correlations(track, companion, view)
        except ValueError as exc:   # no bin of the track meets the other track's bins
            companion, why = None, f'the {ORIENTATION_TRACKS[name]} track meets no bin of this E1: {exc}'
    rows = {}
    for region in view.itertuples(index=False):
        key = str(region.name)
        rho_used, rho_other = used_rho.get(key, {}).get('E1'), other.get(key, {}).get('E1')
        row = {'orienting_track': used, 'n_bins': n_bins.get(key), 'min_n': min_n,
               f'rho_{used}': rho_used, f'rho_{name}': rho_other,
               'agree': None if rho_used is None or rho_other is None else bool(rho_other > 0),
               'not_evaluable': None, 'note': None if rho_other is not None else why}
        if rho_used is None:
            short = short_of(n_bins.get(key, 0), min_n, 'bins with data', 'an eigenvector') if min_n else None
            row['not_evaluable'] = (not_computed.get(key) or (short or {}).get('not_evaluable')
                                    or 'E1 has no Spearman correlation with the orienting track in this region (fewer than '
                                       'two bins with both values, or a constant track)')
        rows[key] = row
    return rows


def phasing_track(ctx, obj, size, bins, params, inputs):
    """(the phasing frame COORDS + GC, its source text): the GC table of the assembly (orientation_track=gc, the
    default) or the gene density of the bound gene annotation on these bins (orientation_track=gene_density)."""
    track = orientation_mode(params)
    if track not in ORIENTATION_TRACKS:
        raise ValueError(f"orientation_track must be assembly_gc, gc, gene_density or registered_signal, got {track!r}")
    if track == 'gc':
        return gc(ctx, obj, size)[COORDS + ['GC']], gc_table_text(ctx, obj.facts['reference']['assembly'], size)
    if track == 'registered_signal':
        signals = inputs.get('signal') or []
        if len(signals) != 1:
            raise ValueError('orientation_track=registered_signal needs one signal_track in orientation_signal_sets')
        signal = signals[0]
        bins = bins[COORDS].assign(chrom=bins.chrom.astype(str))
        value, covered = signal_means(ctx, obj, bins, signal, signal_table(signal), {})
        identity = signal_identity(signal)
        source = (f"registered signal {identity['name']} (object {identity['object_id']}, "
                  f"content hash {identity['content_hash']})")
        return bins.assign(GC=value, covered_bp=covered), source
    genes = inputs.get('genes') or []
    if len(genes) != 1:
        raise ValueError('orientation_track=gene_density needs one registered gene annotation bound to genes '
                         f'(orientation_gene_sets=["<gene set>"]); {len(genes)} given')
    return gene_density(genes[0], bins), gene_table_text(genes[0])


def require_track_coverage(clr, phase, view, weight, matrix, basis):
    """cooltools eigs_cis needs the phasing track to give a value to at least one bin of the view that has a finite
    weight; it otherwise stops with "no track values assigned to cooler bintable". Say both sides instead: where the
    track has values, and which bins of the matrix have a finite weight in the view."""
    bins = clr.bins()[:]
    in_view = np.zeros(len(bins), bool)
    for region in view.itertuples(index=False):
        in_view |= _in_region(bins, region).to_numpy()
    weighted = in_view & (np.isfinite(bins[weight].to_numpy(float)) if weight else True)
    valued = (bins[['chrom', 'start']].astype({'chrom': str})
              .merge(phase[['chrom', 'start', 'GC']].astype({'chrom': str}).drop_duplicates(['chrom', 'start']), on=['chrom', 'start'], how='left')
              .GC.to_numpy(float))
    if (weighted & np.isfinite(valued)).any():
        return
    track_chroms = list(dict.fromkeys(phase.loc[np.isfinite(phase.GC.to_numpy(float)), 'chrom'].astype(str)))
    view_chroms = list(dict.fromkeys(view.chrom.astype(str)))
    raise DataUnavailable(
        f'the {basis} phasing track gives no value to any bin of {matrix} that has a finite weight {weight} in the view, '
        f'so no eigenvector can be oriented: the track has values on {len(track_chroms)} chromosomes '
        f'({", ".join(track_chroms[:6])}{" …" if len(track_chroms) > 6 else ""}); the matrix has '
        f'{int(weighted.sum())} of its {int(in_view.sum())} bins in the view ({", ".join(view_chroms[:6])}'
        f'{" …" if len(view_chroms) > 6 else ""}) with a finite {weight}'
        + ('; a weight column with no finite value is a balance that did not converge and was stored as NaN: use '
           'another bin size or leave the sample out (exclude_samples)' if in_view.any() and not weighted.any() else ''))


def region_support(clr, phase, view, weight):
    """{region name: (bins with a finite weight, of them bins that also have a value of the phasing track)}: what an eigenvector
    of the region and its orientation can rest on."""
    bins = clr.bins()[:]
    finite = np.isfinite(bins[weight].to_numpy(float)) if weight else np.ones(len(bins), bool)
    valued = (bins[['chrom', 'start']].astype({'chrom': str})
              .merge(phase[['chrom', 'start', 'GC']].astype({'chrom': str}).drop_duplicates(['chrom', 'start']), on=['chrom', 'start'], how='left')
              .GC.to_numpy(float))
    out = {}
    for region in view.itertuples(index=False):
        here = _in_region(bins, region).to_numpy()
        out[str(region.name)] = (int((here & finite).sum()), int((here & finite & np.isfinite(valued)).sum()))
    return out


def regions_without_eigenvector(support, view, min_n, weight, basis, matrix):
    """{region name: reason in words} of the regions that cannot have an oriented eigenvector: fewer bins with data than cooltools
    eigs_cis needs (it gives no eigenvector for a region of ignore_diags + 3 bins or fewer), or no bin that also has a phasing-track
    value. Such a region is a row with n, the minimum and this reason, never a stopped step (cooltools raises 'no track values
    assigned to region' for it) and never left out without a word."""
    left_out = {}
    for region in view.itertuples(index=False):
        name = str(region.name)
        n, valued = support[name]
        short = short_of(n, min_n, 'bins with data', 'an eigenvector')
        if short:
            left_out[name] = f"{short['not_evaluable']} (finite {weight} of {matrix})"
        elif not valued:
            left_out[name] = (f'no bin of {name} has both a finite {weight} and a value of the {basis} track, so E1 cannot be oriented '
                              f'({n} bins have a finite {weight})')
    return left_out


def resolve_method(method, inputs):
    """The method as named: cooltools reads a cooler matrix, so an explicit cooltools on a Juicer map is refused with the way
    on (the plan converts a .hic to a cooler first; a dense Juicer matrix has no conversion, so it is refused here with the way on)."""
    matrices = inputs.get('matrix') or []
    fmt = _juicer.format_of(matrices[0]) if matrices else None
    if method == 'cooltools' and fmt not in (None, 'cooler'):
        raise ValueError(f"method=cooltools reads a cooler/mcool matrix; the matrix of {matrices[0].facts.get('sample')} is {fmt} "
                         "(a Juicer map): use method=custardpy_juicer, which runs CustardPy's own PC1 (h1d) in its image "
                         'on the Juicer dense matrices or the .hic, or register an mcool of the sample')
    return method


def juicer_track(ctx, inputs, params):
    """method=custardpy_juicer: CustardPy's Juicer PC1 on the sample's Juicer map (custardpy_pc1.py: the .hic, or the
    registered dense matrices), then the same GC orientation as the cooltools path. Returns what run() needs of the
    cooltools path: the object the facts are read from, the view, the GC phasing track, the track, the provenance, the
    settings and the commands, and the ids of the objects the track was made from."""
    source = custardpy_pc1.pick_inputs(inputs, params)
    obj, resolution, norm = source.obj, source.resolution, source.norm
    view, sizes = custardpy_pc1.view_of(obj, params)
    track, commands, not_computed = custardpy_pc1.compute(ctx, source, view, sizes, params['n_eigs'])
    phase, phase_source = phasing_track(ctx, obj, resolution, track, params, inputs)
    dense = source.kind == 'dense'
    ids = ({'source_matrix': obj.object_id} if dense else
           {'source_hic': obj.object_id, 'source_matrix': source.matrix.object_id if source.matrix is not None else None})
    provenance = dict(
        image=Path(ctx.container.image).name, normalization=norm, resolution=resolution, input='juicer_dense' if dense else 'hic',
        hic=None if dense else obj.object_id, source_matrix=ids['source_matrix'], commands={name: line for name, line in ctx.container.commands.items() if name in commands},
        h1d_sign_option=('none: h1d is not given -p (gene density); the sign is set by Spearman ρ with '
                         f'{ORIENTATION_TRACKS[orientation_mode(params)]} after the call'))
    settings = {
        'e1_source': (f"CustardPy PC1 (h1d) on the registered Juicer dense matrices of sample {obj.facts['sample']} (not a cooler)" if dense
                      else f"CustardPy Juicer PC1 on the .hic of sample {obj.facts['sample']} (not a cooler)"),
        'axis_rule': 'axis=E1: PC1 from h1d one PC1, the only eigenvector it writes; E2 and E3 are empty',
        'juicer normalization': (f'{norm} (as registered) on {resolution} bp bins, the dense matrices CustardPy makeMatrix_intra.sh wrote' if dense
                                 else f'{norm} on {resolution} bp bins (juicer_tools dump observed)'),
        'phasing_scope': f"per chromosome (view=chrom): {len(view)} regions, each oriented on its own: {','.join(map(str, view.name))}",
        'phasing_track_source': phase_source}
    return obj, view, phase, track, provenance, settings, commands, ids, norm, not_computed


def cooltools_track(ctx, obj, params, backend, axis, inputs=None):
    """method=cooltools: E1.. of the cooler by cooltools eigs_cis."""
    clr = cooler.Cooler(obj.uri)
    view = view_for(clr, ctx, obj, params)
    phase, phase_source = phasing_track(ctx, obj, int(clr.binsize), clr.bins()[:][COORDS], params, inputs or {})
    basis = ORIENTATION_TRACKS[orientation_mode(params)]
    provenance, settings = None, {'e1_source': matrix_source(obj.facts), 'axis_rule': f'axis={axis}: {AXIS_RULES[axis]}'}
    eigvals = None
    chosen = {str(name): 1 for name in view.name}
    correlations, choices = {}, {}
    floor, margin = params.get('axis_floor', AXIS_FLOOR), params.get('axis_margin', AXIS_MARGIN)
    dominance = params.get('axis_dominance', AXIS_DOMINANCE)
    if backend == 'library':
        # before the seed and the eigsh patch below, which only the try/finally restores
        require_track_coverage(clr, phase, view, params['weight'], matrix_source(obj.facts), basis)
        stats_unused = {}
        ignore_diags, ignore_source = diagonal_mask(clr, params['weight'])
        left_out = regions_without_eigenvector(region_support(clr, phase, view, params['weight']), view, ignore_diags + 4,
                                               params['weight'], basis, matrix_source(obj.facts))
        full_view = view
        view = view.loc[~view.name.astype(str).isin(left_out)].reset_index(drop=True)
        if view.empty:
            raise DataUnavailable('no region of ' + matrix_source(obj.facts) + ' can have an oriented eigenvector: '
                                  + '; '.join(f'{name}: {reason}' for name, reason in list(left_out.items())[:3])
                                  + (f' (and {len(left_out) - 3} more)' if len(left_out) > 3 else ''))
        aligned_phase = align_track_with_cooler(phase[COORDS + ['GC']], clr, view_df=view, clr_weight_name=params['weight'],
                                        mask_clr_bad_bins=True, drop_track_na=True)

        variance_fractions = {}
        frobenius_squared = None
        want_fraction = params.get('e1_variance_fraction', False)

        def phase_regions(compute, regions):
            nonlocal frobenius_squared
            # Phase each region before cooltools writes it back to the bin table. Adjacent arms can share a bin.
            for region in regions:
                frobenius_squared = None
                coords, values, vectors = compute(region)
                phase_values = bioframe.select(aligned_phase, coords).value.to_numpy()
                order, phased, rho, choice = gc_axis(vectors, phase_values, axis, floor, margin, dominance)
                name = str(region[3])
                chosen[name] = int(order[0]) + 1
                correlations[name] = rho
                choices[name] = choice
                if want_fraction:
                    variance_fractions[name] = (float(values[order[0]] ** 2 / frobenius_squared)
                                                if frobenius_squared else np.nan)
                yield coords, values[order], phased

        state = np.random.get_state()
        np.random.seed(params['seed'])
        settings['cooltools.eigs_cis ignore_diags'], settings['diagonal mask source'] = ignore_diags, ignore_source
        settings['cooltools.eigs_cis phasing_track'] = f'{basis} (every region of this sample is oriented by the same {basis} track)'
        settings['phasing_track_source'] = phase_source
        settings['phasing_scope'] = (('per chromosome' if params['view'] == 'chrom' else 'per chromosome arm')
                                     + f" (view={params['view']}): {len(view)} regions, each oriented on its own: {','.join(map(str, view.name))}")
        settings['balance_scope'] = balance_scope(clr, obj, params['weight'])
        # cooltools calls scipy eigsh without a start vector; scipy then draws one from OS
        # entropy on every call, so the same matrix gave E1 differing in the last bits and a
        # new object id each run. Each call starts from a generator seeded with `seed`.
        eigsh = scipy.sparse.linalg.eigsh
        def seeded_eigsh(matrix, *args, **kwargs):
            nonlocal frobenius_squared
            if want_fraction:
                # cooltools passes the masked, clipped, centred O/E matrix to eigsh.
                # The zero rows it drops contribute nothing to its squared Frobenius norm.
                frobenius_squared = np.einsum('ij,ij->', matrix, matrix)
            return eigsh(matrix, *args, rng=np.random.default_rng(params['seed']), **kwargs)

        scipy.sparse.linalg.eigsh = seeded_eigsh
        settings['scipy eigsh starting vector'] = f"numpy.random.default_rng({params['seed']}) for each region"
        try:
            with threadpool_limits(limits=1):
                eigvals, track = cooltools.eigs_cis(
                    clr, view_df=view, n_eigs=params['n_eigs'],
                    ignore_diags=settings['cooltools.eigs_cis ignore_diags'], clr_weight_name=params['weight'],
                    clip_percentile=params['clip_percentile'], map=phase_regions)
        finally:
            np.random.set_state(state)
            scipy.sparse.linalg.eigsh = eigsh
        if want_fraction:
            eigvals['e1_variance_fraction'] = eigvals.name.astype(str).map(variance_fractions)
        if left_out:
            # a region without an eigenvector stays in the table, with no value (as cooltools writes a region it cannot decompose)
            ordered = clr.bins()[:][COORDS]
            here = pd.concat([ordered[_in_region(ordered, r)] for r in full_view.itertuples(index=False) if str(r.name) in left_out])
            columns = [c for c in track.columns if c not in COORDS]
            track = ordered.merge(pd.concat([track, here.reindex(columns=[*COORDS, *columns])]), on=COORDS, how='inner')
            rows = full_view.loc[full_view.name.astype(str).isin(left_out)]
            eigvals = pd.concat([eigvals, rows.reindex(columns=eigvals.columns)])
            position = {str(n): i for i, n in enumerate(full_view.name)}
            eigvals = (eigvals.assign(_at=eigvals.name.astype(str).map(position)).sort_values('_at').drop(columns='_at')
                       .reset_index(drop=True))
            correlations.update({name: {'E1': None, 'E2': None, 'n': 0} for name in left_out})
            choices.update({name: None for name in left_out})
        view = full_view
    else:
        raise ValueError(f'unknown eigs_cis backend: {backend}')
    stats_unused = {**stats_unused,
                    'normalization': 'method=cooltools reads the cooler weight column (weight), not a Juicer normalization',
                    'resolution': 'method=cooltools takes the bin size of the matrix'}
    return view, track, eigvals, chosen, correlations, provenance, settings, stats_unused, left_out, choices, phase


def run(ctx, inputs, params):
    method = params.get('method', 'cooltools')
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    method = resolve_method(method, inputs)
    if method == 'cooltools' and not inputs.get('matrix'):
        raise ValueError('method=cooltools reads the cooler/mcool matrix, and none is bound to this step; for a sample with '
                         'only a Juicer .hic use method=custardpy_juicer')
    obj = one(inputs, 'matrix') if method == 'cooltools' else None
    backend = params.get('backend', 'library')
    axis = params.get('axis', 'E1')
    if axis not in AXES:
        raise ValueError(f"axis must be one of {', '.join(AXES)}, got {axis!r}")
    requested_axis = axis
    if backend != 'library':
        raise ValueError(f'backend must be library, got {backend!r}: the compartment axis is computed here')
    if method == 'custardpy_juicer':
        axis = 'E1'
    if method == 'custardpy_juicer':
        obj, view, phase, track, provenance, settings, commands, source_ids, used_norm, not_computed = juicer_track(ctx, inputs, {**params, 'axis': axis})
        eigvals = None
        chosen = {str(name): 1 for name in view.name}
        choices = None
        correlations = phase_juicer(track, phase, view)
        stats_unused = {
            'backend': 'method=custardpy_juicer runs CustardPy h1d on the Juicer map and reads no cooler',
            'weight': 'the normalization is the Juicer one (normalization), not a cooler weight column',
            'clip_percentile': 'h1d one PC1 has its own steps (observed / distance-mean expected, Pearson, PCA); no clipping',
            'seed': 'h1d one PC1 starts its randomized SVD from numpy\'s generator, which h1d_expect_once.py seeds with a fixed constant, so the PC1 is the same on every run'}
    else:
        view, track, eigvals, chosen, correlations, provenance, settings, stats_unused, not_computed, choices, phase = cooltools_track(
            ctx, obj, params, backend, axis, inputs)
        commands = None
    track = track.loc[track.chrom.isin(view.chrom), COORDS + [f'E{i+1}' for i in range(params['n_eigs'])]]
    candidates = params['n_eigs'] if method == 'cooltools' else 1
    orientation_track = orientation_mode(params)
    basis = ORIENTATION_TRACKS[orientation_track]
    if orientation_track == 'registered_signal':
        signal = signal_identity(one(inputs, 'signal'))
        basis = f"registered signal {signal['name']}"
    # the other track beside the one that oriented E1: does it give E1 the same sign? (one row per region, always)
    size = int(np.median((track.end - track.start).to_numpy())) if len(track) else 0
    companion, other_name, other_why = other_track(ctx, obj, size, track[COORDS].reset_index(drop=True), orientation_track, inputs)
    if method == 'cooltools':
        clr = cooler.Cooler(obj.uri)
        weights = clr.bins()[:][COORDS].assign(ok=np.isfinite(clr.bins()[params['weight']][:].to_numpy(float)))
        n_bins = {str(r.name): int(weights.ok[_in_region(weights, r)].sum()) for r in view.itertuples(index=False)}
        # cooltools eigs_cis gives NaN for a region with no more than ignore_diags + 3 bins with data (cis_eig)
        min_n = int(settings['cooltools.eigs_cis ignore_diags']) + 4
    else:
        n_bins = {str(r.name): int(track.loc[_in_region(track, r), 'E1'].notna().sum()) for r in view.itertuples(index=False)}
        min_n = None
    agreement = orientation_agreement(track, view, orientation_track, correlations, companion, other_name, other_why,
                                      {k: v for k, v in (not_computed or {}).items()}, n_bins, min_n)
    source = {'source_matrix': obj.object_id} if method == 'cooltools' else source_ids
    # the track names its sample and condition itself: the engine copies them from a parent only when the step has one
    # input object (or walks one with for_each), and a call that reads a single matrix beside a gene annotation has neither
    facts = dict(sample=obj.facts['sample'],
                 bin_size_bp=int(clr.binsize) if method == 'cooltools' else int(provenance['resolution']), **({'condition': obj.facts['condition']} if 'condition' in obj.facts else {}),
                 **source, members=obj.facts.get('members', [obj.facts['sample']]), orientation_basis='GC',
                 correlation_metric='spearman', axis_candidates=candidates if axis != 'E1' else 1,
                 orientation=dict(rule=(f'E1 holds {AXIS_RULES[axis]}. It is signed for positive Spearman ρ '
                                        f'with {basis} in each region. Positive E1 = A.'),
                                  reason='the sign of E1 is set by positive Spearman rho with the phasing track (Open2C 2024, Compartmentalization and Fig. 3C)',
                                  aligned=f'every sample uses the same {basis} track',
                                  oriented_regions={name: (v['E1'] is not None and v['E1'] > 0)
                                                    for name, v in correlations.items()}),
                 regions={'view': params['view'], 'regions': view.values.tolist()},
                 eigvec_index=chosen,
                 random_seed=params['seed'] if method == 'cooltools' else None,
                 gc_correlation=correlations,
                 orientation_agreement={'orienting_track': orientation_track, 'other_track': other_name,
                                        'other_track_available': companion is not None, 'regions': agreement})
    if provenance is not None:
        facts['custardpy_juicer'] = provenance
    if method != 'cooltools':
        # recorded only off the default, so a default track's facts and file stay as they were before method existed
        facts['method'] = method
    facts['axis'] = axis
    if choices is not None:
        # every region's |rho| by eigenvalue rank, the index taken, why, and the sentence for a region that is not plain E1
        # (compartment_orientation reads it; the chosen-order gc_correlation / gene_density_correlation stay for the check)
        facts['axis_choice'] = {name: choice for name, choice in choices.items() if choice is not None}
    if orientation_track == 'gene_density':
        # recorded only off the default, so a default track's facts and file stay as they were before orientation_track
        # existed; the correlations are with gene density, so they are not filed as gc_correlation
        genes = one(inputs, 'genes')
        facts.update(orientation_basis='gene_density', orientation_track=orientation_track,
                     orientation_genes={'object_id': genes.object_id, 'sample': genes.facts.get('sample')},
                     gene_density_correlation=facts.pop('gc_correlation'))
    elif orientation_track == 'registered_signal':
        facts.update(orientation_basis=basis, orientation_track=signal['name'],
                     orientation_signal={**signal, 'regions': {
                         str(region.name): {'covered_bp': int(phase.loc[_in_region(phase, region), 'covered_bp'].sum()),
                                            'bins_with_signal': int(np.isfinite(phase.loc[_in_region(phase, region), 'GC']).sum())}
                         for region in view.itertuples(index=False)}},
                     registered_signal_correlation=facts.pop('gc_correlation'))
    if not_computed:
        facts['e1_not_computed'] = {chrom: {'reason': reason} for chrom, reason in not_computed.items()}
    stronger = (sum(c['abs_rho'].get('E2') is not None and c['abs_rho']['E1'] is not None
                    and c['abs_rho']['E2'] > c['abs_rho']['E1'] for c in facts['axis_choice'].values())
                if choices is not None else 0)
    effective = {**({'axis': axis} if requested_axis != axis else {}),
                 **({'normalization': used_norm} if method == 'custardpy_juicer' and used_norm != params.get('normalization') else {})}
    track_file = 'track/pc1.parquet' if method == 'cooltools' else 'pc1.parquet'
    files = {'track': write_table(ctx, track_file, track, facts)}
    output_facts = {'track': facts}
    if method == 'cooltools':
        if eigvals is None:
            eigvals = view.iloc[:0].reindex(columns=[*view.columns, *(
                f'eigval{i + 1}' for i in range(params['n_eigs']))])
        eigval_facts = {'sample': obj.facts['sample'], **({'condition': obj.facts['condition']} if 'condition' in obj.facts else {}),
                        **source}
        files['eigvals'] = write_table(ctx, 'eigvals/eigvals.parquet', eigvals, eigval_facts)
        output_facts['eigvals'] = eigval_facts
    return outputs(files, facts=output_facts,
                   stats={'n_bins': len(track), 'n_e2_stronger_regions': stronger,
                          'n_axis_switched_regions': sum(index != 1 for index in chosen.values()),
                          **({'axis_notes': {name: c['note'] for name, c in facts['axis_choice'].items() if c['note']}}
                             if choices is not None else {}),
                          'settings': settings,
                          'unused_params': stats_unused, **({'container_commands': commands} if commands else {}),
                          **({'effective_params': effective} if effective else {})})

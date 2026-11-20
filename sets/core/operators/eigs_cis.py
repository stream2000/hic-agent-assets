"""Cold-record GC-phased eigenvectors; the same primitive for samples and reference."""
import hashlib
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
import scipy.sparse.linalg
from threadpoolctl import threadpool_limits
from ._common import COORDS, balance_scope, one, output, write_table
from .overview_science import diagonal_mask, gc, view_for
from ._custardpy import eigen_product
from . import _juicer, custardpy_pc1


def _pearson(x, y):
    """Pearson r on the finite pairs; None when fewer than two pairs or either side is constant."""
    pairs = np.isfinite(x) & np.isfinite(y)
    x, y = x[pairs], y[pairs]
    if len(x) >= 2 and x.nunique() > 1 and y.nunique() > 1:
        return float(np.corrcoef(x, y)[0, 1])
    return None


def _in_region(frame, region):
    return frame.chrom.eq(region.chrom) & frame.start.lt(region.end) & frame.end.gt(region.start)


def gc_correlations(track, phase, view):
    """Pearson correlations on the finite coordinate pairs actually returned."""
    frame = track.merge(phase, on=COORDS)
    correlations = {}
    for region in view.itertuples(index=False):
        rows = frame.loc[_in_region(frame, region)]
        correlations[str(region.name)] = {name: _pearson(rows[name], rows.GC) if name in rows else None
                                          for name in ('E1', 'E2')}
    return correlations


E1_ON_MISMATCH = ('withhold', 'keep')


def mismatched_regions(correlations):
    """{region: reason} for the regions whose E1 is not the GC axis, by the pc1_orientation check's rule: r(E1, GC) <= 0,
    or |r(E2, GC)| > |r(E1, GC)|. A region without an E1 correlation is not judged (the check says unchecked)."""
    out = {}
    for name, v in correlations.items():
        e1, e2 = v.get('E1'), v.get('E2')
        if e1 is None or not np.isfinite(e1):
            continue
        if e1 <= 0:
            out[name] = 'E1 is not positively correlated with GC'
        elif e2 is not None and np.isfinite(e2) and abs(e2) > abs(e1):
            out[name] = 'E2 is more GC-correlated than E1: E1 may not be the A/B axis here'
    return out


def withhold_e1(track, view, correlations, mode):
    """e1_on_mismatch=withhold (the default, coordinator B5 11-20): E1 is NaN in every region whose E1 is not the GC
    axis, so nothing downstream reads A/B there, and the other regions are as computed; E2.. are kept. Returns the
    track and {region: {r_e1_gc, r_e2_gc, reason}} (empty with keep, which accept=["pc1_orientation"] sets)."""
    if mode not in E1_ON_MISMATCH:
        raise ValueError(f"e1_on_mismatch must be one of {', '.join(E1_ON_MISMATCH)}, got {mode!r}")
    reasons = mismatched_regions(correlations) if mode == 'withhold' else {}
    if not reasons:
        return track, {}
    track = track.copy()
    for region in view.itertuples(index=False):
        if str(region.name) in reasons:
            track.loc[_in_region(track, region), 'E1'] = np.nan
    return track, {name: dict(r_e1_gc=correlations[name].get('E1'), r_e2_gc=correlations[name].get('E2'), reason=reason)
                   for name, reason in reasons.items()}


METHODS = ('auto', 'cooltools', 'custardpy_juicer')
AXES = ('E1', 'gc')
AXIS_RULES = {
    'E1': 'E1 in every region (cooltools eigs_cis order); the other eigenvectors are not taken',
    'gc': 'in every region the eigenvector (of the n_eigs computed) with the largest |Pearson r| with GC; it goes into '
          'column E1 with its sign set so that r > 0, and the E1 computed first takes its column; ties keep the lower '
          'index; a region without a GC correlation keeps E1',
}


def gc_axis(track, phase, view, n_eigs):
    """axis=gc: per region, swap the eigenvector most correlated with GC (by |r|) into column E1, oriented so r > 0.
    Returns the track and {region: 1-based index of the eigenvector now in E1}. Rows keep their order and index."""
    names = [f'E{i + 1}' for i in range(n_eigs)]
    gcs = track[COORDS].merge(phase, on=COORDS, how='left').GC.to_numpy()   # left merge keeps the track's row order
    chosen = {}
    for region in view.itertuples(index=False):
        mask = _in_region(track, region).to_numpy()
        gc_values = pd.Series(gcs[mask])
        best, best_r = 1, None
        for k, name in enumerate(names, 1):
            r = _pearson(pd.Series(track.loc[mask, name].to_numpy()), gc_values)
            if r is not None and (best_r is None or abs(r) > abs(best_r)):
                best, best_r = k, r
        chosen[str(region.name)] = best
        rows = track.index[mask]
        if best != 1:
            track.loc[rows, ['E1', names[best - 1]]] = track.loc[rows, [names[best - 1], 'E1']].to_numpy()
        if best_r is not None and best_r < 0:
            track.loc[rows, 'E1'] = -track.loc[rows, 'E1']
    return track, chosen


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


def resolve_method(method, inputs):
    """auto: cooltools on a cooler matrix (nothing changes for a cooler), CustardPy's Juicer PC1 on a Juicer map (dense
    matrices or .hic) or on a bound .hic. An explicit cooltools on a Juicer map is refused with the way on."""
    matrices = inputs.get('matrix') or []
    fmt = _juicer.format_of(matrices[0]) if matrices else None
    if method == 'auto':
        if fmt == 'cooler':
            return 'cooltools'
        if matrices or inputs.get('hic'):
            return 'custardpy_juicer'
        raise ValueError('method=auto has neither a matrix nor a .hic bound to this step')
    if method == 'cooltools' and fmt not in (None, 'cooler'):
        raise ValueError(f"method=cooltools reads a cooler/mcool matrix; the matrix of {matrices[0].facts.get('sample')} is {fmt} "
                         "(a Juicer map): use method=auto (or custardpy_juicer), which runs CustardPy's own PC1 (h1d) in its image "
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
    phase = gc(ctx, obj, resolution)[COORDS + ['GC']]
    track, commands = custardpy_pc1.compute(ctx, source, view, sizes, params['n_eigs'])
    # h1d writes only PC1, with a sign that is arbitrary until set: the one rule, positive correlation with GC per
    # region (gc_axis over the single eigenvector there is), as for the cooltools E1.
    track, _ = gc_axis(track, phase, view, 1)
    dense = source.kind == 'dense'
    ids = ({'source_matrix': obj.object_id} if dense else
           {'source_hic': obj.object_id, 'source_matrix': source.matrix.object_id if source.matrix is not None else None})
    provenance = dict(
        image=Path(ctx.container.image).name, normalization=norm, resolution=resolution, input='juicer_dense' if dense else 'hic',
        hic=None if dense else obj.object_id, source_matrix=ids['source_matrix'], commands={name: line for name, line in ctx.container.commands.items() if name in commands},
        h1d_sign_option='none: h1d is not given -p (gene density); the sign is set by GC after the call')
    settings = {
        'e1_source': (f"CustardPy PC1 (h1d) on the registered Juicer dense matrices of sample {obj.facts['sample']} (not a cooler)" if dense
                      else f"CustardPy Juicer PC1 on the .hic of sample {obj.facts['sample']} (not a cooler)"),
        'axis_rule': 'axis=E1: PC1 from h1d one PC1, the only eigenvector it writes; E2 and E3 are empty',
        'juicer normalization': (f'{norm} (as registered) on {resolution} bp bins, the dense matrices CustardPy makeMatrix_intra.sh wrote' if dense
                                 else f'{norm} on {resolution} bp bins (juicer_tools dump observed)'),
        'phasing_scope': f"per chromosome (view=chrom): {len(view)} regions, each oriented on its own: {','.join(map(str, view.name))}",
        'phasing_track_source': gc_table_text(ctx, obj.facts['reference']['assembly'], resolution)}
    return obj, view, phase, track, provenance, settings, commands, ids, norm


def cooltools_track(ctx, obj, params, backend, axis):
    """method=cooltools: E1.. of the cooler by cooltools eigs_cis (backend=library), or read from a CustardPy product."""
    clr = cooler.Cooler(obj.uri)
    view = view_for(clr, ctx, obj, params)
    phase = gc(ctx, obj, int(clr.binsize))[COORDS + ['GC']]
    provenance, settings = None, {'e1_source': matrix_source(obj.facts), 'axis_rule': f'axis={axis}: {AXIS_RULES[axis]}'}
    if backend == 'custardpy_product':
        track, provenance = eigen_product(params['custardpy_product'], params['n_eigs'])
        # The product's columns are read as recorded; weight, clip and sort were checked above against its conventions.
        stats_unused = {'seed': 'backend=custardpy_product reads the existing product and computes no eigenvectors'}
    elif backend == 'library':
        stats_unused = {'custardpy_product': 'backend=library computes here and reads no CustardPy product'}
        state = np.random.get_state()
        np.random.seed(params['seed'])
        settings['cooltools.eigs_cis ignore_diags'], settings['diagonal mask source'] = diagonal_mask(clr, params['weight'])
        settings['cooltools.eigs_cis phasing_track'] = 'GC (every region of this sample is oriented by the same GC track)'
        settings['phasing_track_source'] = gc_table_text(ctx, obj.facts['reference']['assembly'], int(clr.binsize))
        settings['phasing_scope'] = (('per chromosome' if params['view'] == 'chrom' else 'per chromosome arm')
                                     + f" (view={params['view']}): {len(view)} regions, each oriented on its own: {','.join(map(str, view.name))}")
        settings['balance_scope'] = balance_scope(clr, obj, params['weight'])
        # cooltools calls scipy eigsh without a start vector; scipy then draws one from OS
        # entropy on every call, so the same matrix gave E1 differing in the last bits and a
        # new object id each run. Each call starts from a generator seeded with `seed`.
        eigsh = scipy.sparse.linalg.eigsh
        scipy.sparse.linalg.eigsh = lambda *a, **k: eigsh(*a, rng=np.random.default_rng(params['seed']), **k)
        settings['scipy eigsh starting vector'] = f"numpy.random.default_rng({params['seed']}) for each region"
        try:
            with threadpool_limits(limits=1):
                _, track = cooltools.eigs_cis(
                    clr, phasing_track=phase, view_df=view, n_eigs=params['n_eigs'],
                    ignore_diags=settings['cooltools.eigs_cis ignore_diags'], clr_weight_name=params['weight'],
                    clip_percentile=params['clip_percentile'], sort_metric=params['sort_metric'])
        finally:
            np.random.set_state(state)
            scipy.sparse.linalg.eigsh = eigsh
    else:
        raise ValueError(f'unknown eigs_cis backend: {backend}')
    stats_unused = {**stats_unused,
                    'normalization': 'method=cooltools reads the cooler weight column (weight), not a Juicer normalization',
                    'resolution': 'method=cooltools takes the bin size of the matrix'}
    return view, phase, track, provenance, settings, stats_unused


def run(ctx, inputs, params):
    method = params.get('method', 'auto')
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    asked = method
    method = resolve_method(method, inputs)
    if method == 'cooltools' and not inputs.get('matrix'):
        raise ValueError('method=cooltools reads the cooler/mcool matrix, and none is bound to this step; for a sample with '
                         'only a Juicer .hic use method=custardpy_juicer')
    obj = one(inputs, 'matrix') if method == 'cooltools' else None
    backend = params.get('backend', 'library')
    axis = params.get('axis', 'E1')
    if axis not in AXES:
        raise ValueError(f"axis must be one of {', '.join(AXES)}, got {axis!r}")
    if backend == 'custardpy_product' and axis != 'E1':
        raise ValueError('backend=custardpy_product allows only axis=E1: the product is read as recorded and its E1 '
                         'is the compartment track CustardPy makeEigen_cool exported; choosing another eigenvector '
                         'would no longer be that product (use backend=library to choose the axis by GC)')
    if backend == 'custardpy_product' and (
            params['view'] != 'chrom' or params['weight'] != 'weight'
            or params['clip_percentile'] != 99.9 or params['sort_metric'] is not None):
        raise ValueError('CustardPy makeEigen_cool product requires view=chrom, weight=weight, '
                         'clip_percentile=99.9 and sort_metric=null')
    if method == 'custardpy_juicer':
        obj, view, phase, track, provenance, settings, commands, source_ids, used_norm = juicer_track(ctx, inputs, params)
        stats_unused = {
            'backend': 'method=custardpy_juicer runs CustardPy h1d on the Juicer map and reads no cooler or product',
            'weight': 'the normalization is the Juicer one (normalization), not a cooler weight column',
            'clip_percentile': 'h1d one PC1 has its own steps (observed / distance-mean expected, Pearson, PCA); no clipping',
            'sort_metric': 'h1d writes one eigenvector; nothing to sort',
            'seed': 'h1d one PC1 is deterministic at the 6 decimals it writes (same output with any numpy seed)'}
    else:
        view, phase, track, provenance, settings, stats_unused = cooltools_track(ctx, obj, params, backend, axis)
        commands = None
    track = track.loc[track.chrom.isin(view.chrom), COORDS + [f'E{i+1}' for i in range(params['n_eigs'])]]
    chosen = {str(name): 1 for name in view.name}
    if axis == 'gc':
        track, chosen = gc_axis(track.copy(), phase, view, params['n_eigs'])
    correlations = gc_correlations(track, phase, view)
    # the correlations are those of the E1 computed; the regions where it is not the GC axis are then left out
    track, withheld = withhold_e1(track, view, correlations, params.get('e1_on_mismatch', 'withhold'))
    source = {'source_matrix': obj.object_id} if method == 'cooltools' else source_ids
    facts = dict(sample=obj.facts['sample'], **source,
                 members=obj.facts.get('members', [obj.facts['sample']]), orientation_basis='GC',
                 orientation=dict(rule='each region: sign of E1 set so that Pearson r(E1, GC) > 0; positive E1 = A'
                                       if axis == 'E1' else
                                       'each region: E1 is the eigenvector with the largest |Pearson r| with GC '
                                       '(eigvec_index), sign set so that r(E1, GC) > 0; positive E1 = A',
                                  reason='A compartments are GC- and gene-rich, so GC-phased signs are comparable '
                                         'across samples and conditions',
                                  aligned='every sample phased independently against the same GC track',
                                  oriented_regions={name: (v['E1'] is not None and v['E1'] > 0)
                                                    for name, v in correlations.items()}),
                 regions={'view': params['view'], 'regions': view.values.tolist()},
                 eigvec_index=chosen,
                 random_seed=params['seed'] if method == 'cooltools' and backend == 'library' else None,
                 gc_correlation=correlations)
    if provenance is not None:
        facts['custardpy_product' if method == 'cooltools' else 'custardpy_juicer'] = provenance
    if method != 'cooltools':
        # recorded only off the default, so a default track's facts and file stay as they were before method existed
        facts['method'] = method
    if axis != 'E1':
        # recorded only off the default, so a default track's facts and file stay as they were before axis existed
        facts['axis'] = axis
    if withheld:
        # recorded only where E1 was withheld, so a track without such a region keeps its facts (pc1_orientation reads it)
        facts['e1_withheld'] = withheld
    stronger = sum(v['E1'] is not None and v['E2'] is not None and abs(v['E2']) > abs(v['E1'])
                   for v in correlations.values())
    effective = {**({'method': method} if method != asked else {}),
                 **({'normalization': used_norm} if method == 'custardpy_juicer' and used_norm != params.get('normalization') else {})}
    return output('track', write_table(ctx, 'pc1.parquet', track, facts), facts=facts,
                  stats={'n_bins': len(track), 'n_e2_stronger_regions': stronger,
                         'n_axis_switched_regions': sum(index != 1 for index in chosen.values()),
                         'n_e1_withheld_regions': len(withheld), 'settings': settings,
                         'unused_params': stats_unused, **({'container_commands': commands} if commands else {}),
                         **({'effective_params': effective} if effective else {})})

"""Differential DRF segments by CustardPy's own custardpy_differential_DRF, run unchanged in its image.

The script takes `<map>:<label>` arguments (the first is the reference, `-c` names the labels that are the negative
control group, every other label is the treated group), per chromosome of the genome table computes each sample's
directional relative frequency against the reference, the 99% t intervals of the two groups per bin, and writes the
bins where the intervals are disjoint and |treated mean| > thre, joined into segments, to DifferentialDRFregions.thre<thre>.tsv.

This file only arranges the inputs the way the script reads them and reads its table back:
- Juicer dense matrices: a link tree <label>/Matrix/intrachromosomal/<res>/observed.<norm>.<chrom>.matrix.gz to the
  registered files (the layout the script builds its paths from);
- a .hic: the dense matrix of each chromosome dumped with CustardPy's own two commands (makeMatrix_intra.sh:67 and :73)
  into the same layout, because the script reads a .hic without a normalization (raw counts);
- a cooler: the .mcool path itself, which the script reads as raw counts (balance=False).
PYTHONHASHSEED is fixed: the script orders the treated samples through a Python set, and the order changes the last
digit of the group means."""
from pathlib import Path

import pandas as pd

from ._common import outputs, write_table
from . import _juicer

SCRIPT = '/opt/micromamba/bin/custardpy_differential_DRF'
SCRIPT_FIXED = {'confidence': 0.99, 'median_size': 3, 'rpm_target': 10000000.0}   # hard-coded in the script and library
RESULT = 'DifferentialDRFregions.thre{thre}.tsv'
SEGMENT_COLUMNS = ['chrom', 'start', 'end', 'condition', 'segment_id', 'n_bins', 'maxval', 'maxval_abs', 'direction',
                   'selection_samples']
EXCLUDED = ('chrY', 'chrM')   # the script skips them whatever the genome table says


def _check_params(params):
    for name, fixed in SCRIPT_FIXED.items():
        if name in params and float(params[name]) != fixed:
            raise ValueError(f'{name}={params[name]}: custardpy_differential_DRF has {name} {fixed} written in its code and '
                             'cannot be told another; use the native chain (segment_calling native) for a different value')
    lo, hi = params['drf_range']
    if lo < 0 or lo >= hi:
        raise ValueError('drf_range must be [lower, upper] with 0 <= lower < upper (bp)')


def _split(objects, treated, control_condition):
    """(treated objects, control objects): by the condition fact. An empty treated list is every condition that is not
    a control one; the script has exactly one treated group, so the conditions given are pooled into it."""
    control = [control_condition] if control_condition else []
    by = {}
    for obj in objects:
        by.setdefault(obj.facts['condition'], []).append(obj)
    missing = [c for c in [*treated, *control] if c not in by]
    if missing:
        raise ValueError(f'conditions {missing} have no matrix among the inputs; they have {sorted(by)}')
    treated = list(treated) or [c for c in by if c not in control]
    if not treated:
        raise ValueError('no treated samples: every condition of the inputs is a control condition')
    overlap = set(treated) & set(control)
    if overlap:
        raise ValueError(f'conditions {sorted(overlap)} are both treated and control')
    return treated, [o for c in treated for o in by[c]], [o for c in control for o in by[c]]


def _link(base, label, resolution, norm, chrom, source):
    folder = base / label / 'Matrix' / 'intrachromosomal' / str(resolution)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'observed.{norm}.{chrom}.matrix.gz'
    if not target.exists():
        target.symlink_to(Path(source).resolve())
    return target


def _arrange(ctx, obj, label, chroms, norm, base):
    """The argument `<map>:<label>` the script gets for this map, and what to bind into the image (read-only)."""
    fmt = _juicer.format_of(obj)
    res = _juicer.resolution(obj)
    commands = {}
    if fmt == _juicer.DENSE:
        registered = _juicer.normalization_of(obj, norm)
        files = [_juicer.dense_file(obj, c) for c in chroms]
        for chrom, path in zip(chroms, files):
            _link(base, label, res, registered, chrom, path)
        return str(base / label), [Path(obj.path)], registered, commands
    if fmt == _juicer.HIC:
        norm = _juicer.normalization_of(obj, norm)
        for chrom in chroms:
            matrix, made = _juicer.make_dense(ctx, obj, chrom, norm, ctx.tmp / 'dense' / label / chrom)
            commands.update(made)
            _link(base, label, res, norm, chrom, matrix)
        return str(base / label), [Path(obj.path)], norm, commands
    if obj.facts.get('matrix_format') or not str(obj.path).endswith(('.mcool', '.cool')):
        raise ValueError(f"the matrix of {label} is not a Juicer map or a cooler file: {obj.path}")
    return str(obj.path), [Path(obj.path)], None, commands


def run(ctx, inputs, params):
    _check_params(params)
    objects, reference = inputs['matrices'], inputs['reference_matrix'][0]
    treated_conditions, treated, control = _split(objects, params['selection_conditions'], params['reference_condition'])
    maps = [reference, *treated, *control]
    labels = [o.facts['sample'] for o in maps]
    if len(set(labels)) != len(labels):
        raise ValueError(f'a sample is given twice (reference, treated and control samples must be different maps): {labels}')
    bad = [x for x in labels if ':' in x or ',' in x or ' ' in x]
    if bad:
        raise ValueError(f'sample names {bad} contain a colon, comma or space, which the script\'s command line cannot carry')
    resolution = {_juicer.resolution(o) for o in maps}
    if len(resolution) != 1:
        raise ValueError(f'the maps have different resolutions {sorted(resolution)}')
    resolution = resolution.pop()
    sizes = _juicer.chrom_sizes(reference)
    chroms = params['chroms'] or [c for c in sizes if c not in EXCLUDED]
    for chrom in chroms:
        absent = [o.facts['sample'] for o in maps if chrom not in _juicer.chrom_sizes(o)]
        if chrom not in sizes or absent:
            raise ValueError(f'chromosome {chrom} is not in the reference or in {absent}')
    if any(_juicer.format_of(o) == 'cooler' for o in maps) and params['weight']:
        raise ValueError(f"weight={params['weight']!r}: the script reads a cooler as raw counts (balance=False)")
    base = ctx.tmp / 'maps'
    norm = params['normalization']
    arguments, binds, commands, used = [], [], {}, set()
    for obj, label in zip(maps, labels):
        path, read, used_norm, made = _arrange(ctx, obj, label, chroms, norm, base)
        arguments.append(f'{path}:{label}')
        binds += read
        commands.update(made)
        if used_norm:
            used.add(used_norm)
    if len(used) > 1:
        raise ValueError(f'the maps are normalized differently {sorted(used)}; the script reads one --type for all of them')
    script_type = used.pop() if used else (norm or 'NONE')
    genometable = ctx.tmp / 'genometable.txt'
    genometable.write_text(''.join(f'{c}\t{sizes[c]}\n' for c in chroms))
    odir = ctx.tmp / 'diffDRF'
    control_labels = [o.facts['sample'] for o in control]
    fields = dict(normalization=script_type, genometable=genometable, effect_threshold=params['effect_threshold'],
                  resolution=resolution, distance_min=params['drf_range'][0], distance_max=params['drf_range'][1], odir=odir,
                  control_args=['-c', ','.join(control_labels)] if control_labels else [], inputs=arguments)
    log, command = ctx.container.run('drf', fields, read=binds)
    result = odir / RESULT.format(thre=params['effect_threshold'])
    if not result.exists():
        raise ctx.container.error(f'custardpy_differential_DRF wrote no {result.name}', log)
    raw = pd.read_csv(result, sep='\t')
    condition = '+'.join(treated_conditions)
    frame = raw.rename(columns={'chromosome': 'chrom', 'DRF maxval': 'maxval', 'DRF maxval_abs': 'maxval_abs'})
    frame['chrom'] = frame.chrom.astype(str)
    selection = [*[o.facts['sample'] for o in treated], *control_labels]
    frame['condition'] = condition
    frame['segment_id'] = frame.chrom + ':' + frame.start.astype(str) + '-' + frame.end.astype(str) + ':' + condition
    frame['n_bins'] = ((frame.end - frame.start) // resolution).astype(int)
    frame['direction'] = ['positive' if v > 0 else 'negative' if v < 0 else 'zero' for v in frame.maxval]
    frame['selection_samples'] = ','.join(selection)
    frame = frame[SEGMENT_COLUMNS]
    facts = {'metric': 'custardpy_reference_drf', 'method': 'custardpy_differential_DRF (CustardPy 3.6.1 image)',
             'reference_sample': reference.facts['sample'], 'reference_object': reference.object_id,
             'selection_samples': selection, 'selection_sources': [o.object_id for o in [*treated, *control]],
             'selection_conditions': treated_conditions, 'reference_condition': params['reference_condition'],
             'effect_threshold': params['effect_threshold'], 'confidence': SCRIPT_FIXED['confidence'],
             'drf_range': params['drf_range'], 'normalization': script_type, 'coordinate_system': '0-based half-open',
             'treated_samples': [o.facts['sample'] for o in treated], 'control_samples': control_labels,
             'selection_is_independent_validation': False,
             'peak_rule': 'maxval is the signed mean DRF of the treated group at the bin of largest absolute mean over '
                          'the script\'s pandas label slice start:end, which includes the bin that starts at the segment end'}
    dest = 'result/reference_drf_custardpy/'
    (ctx.staging / dest).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, dest + 'segments.parquet', frame, facts, tsv=True)
    (ctx.staging / dest / result.name).write_text(result.read_text())
    return outputs({'segments': path}, facts={'segments': facts},
                   stats={'n_segments': len(frame), 'container_command': {**commands, 'drf': command},
                          'treated_samples': len(treated), 'control_samples': len(control),
                          **({'effective_params': {'normalization': script_type}} if script_type != norm else {})})

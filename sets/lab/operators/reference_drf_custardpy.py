"""Differential DRF segments by CustardPy's own custardpy_differential_DRF, run unchanged in its image.

The script takes `<map>:<label>` arguments (the first is the reference, `-c` names the labels that are the negative
control group, every other label is the treated group), per chromosome of the genome table computes each sample's
directional relative frequency against the reference, the 99% t intervals of the two groups per bin, and writes the
bins where the intervals are disjoint and |treated mean| > thre, joined into segments, to DifferentialDRFregions.thre<thre>.tsv.

This file only arranges the inputs the way the script reads them and reads its table back:
- Juicer dense matrices: a link tree <label>/Matrix/intrachromosomal/<res>/observed.<norm>.<chrom>.matrix.gz to the
  registered files (the layout the script builds its paths from);
- a .hic: dump the dense matrices for one chromosome with CustardPy's own two commands (makeMatrix_intra.sh:67 and :73)
  into the same layout, run the script with a one-row genome table, then release the dense files before the next call;
- a cooler: the .mcool path itself, which the script reads as raw counts (balance=False).
PYTHONHASHSEED is fixed: the script orders the treated samples through a Python set, and the order changes the last
digit of the group means."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import pandas as pd

from ._common import outputs, write_table
from . import _chromnames, _juicer

SCRIPT = '/opt/micromamba/bin/custardpy_differential_DRF'
SCRIPT_FIXED = {'confidence': 0.99, 'median_size': 3, 'rpm_target': 10000000.0}   # hard-coded in the script and library
RESULT = 'DifferentialDRFregions.thre{thre}.tsv'
SEGMENT_COLUMNS = ['chrom', 'start', 'end', 'condition', 'segment_id', 'n_bins', 'maxval', 'maxval_abs', 'direction',
                   'selection_samples']
DUMP_WORKERS = 16
EXCLUDED = ('Y', 'M')   # (chromnames keys) the script skips chrY and chrM whatever the genome table says


def _check_params(params):
    for name, fixed in SCRIPT_FIXED.items():
        if name in params and float(params[name]) != fixed:
            raise ValueError(f'{name}={params[name]}: custardpy_differential_DRF has {name} {fixed} written in its code and '
                             'cannot be told another; a different value is another measure')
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


def own_names(obj, chroms, sizes):
    """{chrom as the genome table spells it: the name this map gives it} (chr1 / 1 are one when the lengths agree)."""
    mapping = _chromnames.rename(chroms, _juicer.chrom_sizes(obj), sizes)
    return {c: mapping.get(c, c) for c in chroms}


def script_name(chrom):
    """The name the script is given for a chromosome: pandas reads a bare number in the genome table (a map that names
    its chromosomes 1, 2, ... X) as an integer, and the script then fails joining it into its output name
    (custardpy_differential_DRF: odir + '/DRFdiff.' + chr), so such a chromosome is run as chr<number>, as the dense
    step names it (_juicer.make_dense); the segments get the reference map's own name back."""
    return f'chr{chrom}' if str(chrom).isdigit() else chrom


def script_scope(chroms, sizes):
    """Genome table names and the subset the CustardPy executable actually processes."""
    named = _chromnames.spell(chroms, sizes) or [c for c in sizes if _chromnames.key(c) not in EXCLUDED]
    called = [c for c in named if script_name(c) not in ('chrY', 'chrM')]
    return named, called


def _arrange(ctx, obj, label, chroms, norm, base, sizes, fast_gzip):
    """The argument `<map>:<label>` the script gets for this map, and what to bind into the image (read-only). A Juicer
    map is linked under the genome table's chromosome names whatever it calls them itself (a merged reference may
    spell 1 where a sample spells chr1); a cooler is read by the script under its own names, so it must spell them as
    the genome table does."""
    fmt = _juicer.format_of(obj)
    res = _juicer.resolution(obj)
    own = own_names(obj, chroms, sizes)
    commands = {}
    if fmt == _juicer.DENSE:
        registered = _juicer.normalization_of(obj, norm)
        for chrom in chroms:
            _link(base, label, res, registered, script_name(chrom), _juicer.dense_file(obj, own[chrom]))
        return str(base / label), [Path(obj.path)], registered, commands
    if fmt == _juicer.HIC:
        norm = _juicer.normalization_of(obj, norm)
        for chrom in chroms:
            options = {'fast_gzip': True} if fast_gzip else {}
            matrix, made = _juicer.make_dense(ctx, obj, own[chrom], norm, base.parent / 'dense' / label / chrom, **options)
            commands.update(made)
            _link(base, label, res, norm, script_name(chrom), matrix)
        return str(base / label), [Path(obj.path)], norm, commands
    if obj.facts.get('matrix_format') or not str(obj.path).endswith(('.mcool', '.cool')):
        raise ValueError(f"the matrix of {label} is not a Juicer map or a cooler file: {obj.path}")
    if any(own[c] != c for c in chroms):
        raise ValueError(f"the cooler of {label} spells its chromosomes {_chromnames.show(list(own.values()))} and the "
                         f"reference map {_chromnames.show(chroms)}: custardpy_differential_DRF reads a cooler under "
                         "its own names, so all maps must spell them the same way (register the maps with one "
                         "spelling)")
    if any(script_name(c) != c for c in chroms):
        raise ValueError(f"the cooler of {label} names its chromosomes {_chromnames.show(chroms)}: the script reads a "
                         "cooler under its own names and fails on a bare-number name (pandas reads it as an integer); "
                         "register the map's .hic or Juicer dense matrices")
    return str(obj.path), [Path(obj.path)], None, commands


def _run_batch(ctx, maps, chroms, sizes, norm, fields, tmp, log_name, commands):
    arguments, binds, used = [], [], set()
    def arrange(obj):
        label = obj.facts['sample']
        return _arrange(ctx, obj, label, chroms, norm, tmp / 'maps', sizes, fields['dense_gzip_level'] == 1)

    # A .hic batch holds one chromosome. Its maps can be prepared side by side.
    # Keep the argument and provenance order even when commands finish out of order.
    workers = min(DUMP_WORKERS, ctx.nproc, ctx.job_cores or ctx.nproc,
                  sum(_juicer.format_of(obj) == _juicer.HIC for obj in maps))
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            arranged = list(pool.map(arrange, maps))
    else:
        arranged = [arrange(obj) for obj in maps]
    for obj, (path, read, used_norm, made) in zip(maps, arranged):
        arguments.append(f"{path}:{obj.facts['sample']}")
        binds.extend(read)
        commands.update(made)
        if used_norm:
            used.add(used_norm)
    if len(used) > 1:
        raise ValueError(f'the maps are normalized differently {sorted(used)}; the script reads one --type for all of them')
    script_type = used.pop() if used else (norm or 'NONE')
    genometable = tmp / 'genometable.txt'
    genometable.write_text(''.join(f'{script_name(c)}\t{sizes[c]}\n' for c in chroms))
    odir = tmp / 'diffDRF'
    log, command = ctx.container.run('drf', dict(fields, normalization=script_type, genometable=genometable,
                                                odir=odir, inputs=arguments), read=binds, log_name=log_name)
    result = odir / RESULT.format(thre=fields['effect_threshold'])
    if not result.exists():
        raise ctx.container.error(f'custardpy_differential_DRF wrote no {result.name}', log)
    commands[log_name] = command
    return result, script_type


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
    # the genome table spells the chromosomes as the reference map does; each map is read under its own names
    chroms, called = script_scope(params['chroms'], sizes)
    for chrom in chroms:
        absent = [o.facts['sample'] for o in maps if own_names(o, [chrom], sizes)[chrom] not in _juicer.chrom_sizes(o)]
        if chrom not in sizes or absent:
            raise ValueError(f'chromosome {chrom} is not in the reference or in {absent}')
    formats = {_juicer.format_of(o) for o in maps}
    if 'cooler' in formats and params['weight']:
        raise ValueError(f"weight={params['weight']!r}: the script reads a cooler as raw counts (balance=False)")
    norm = params['normalization']
    control_labels = [o.facts['sample'] for o in control]
    fields = dict(effect_threshold=params['effect_threshold'], resolution=resolution,
                  dense_gzip_level=params.get('dense_gzip_level', 9),
                  distance_min=params['drf_range'][0], distance_max=params['drf_range'][1],
                  control_args=['-c', ','.join(control_labels)] if control_labels else [])
    # The script processes the rows of --gt in order and skips these two spellings.
    batches = [[chrom] for chrom in called] if _juicer.HIC in formats and called else [chroms]
    dest = ctx.staging / 'result/reference_drf_custardpy'
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / RESULT.format(thre=params['effect_threshold'])
    commands = {}
    with target.open('wb') as combined:
        for index, batch in enumerate(batches):
            log_name = f'drf.{script_name(batch[0])}' if len(batches) > 1 else 'drf'
            with TemporaryDirectory(dir=ctx.tmp, prefix='drf-') as tmp:
                result, script_type = _run_batch(ctx, maps, batch, sizes, norm, fields, Path(tmp), log_name, commands)
                # Keep the script's header once and copy each chromosome's rows without reformatting them.
                with result.open('rb') as part:
                    header = part.readline()
                    if index == 0:
                        combined.write(header)
                    copyfileobj(part, combined)
    raw = pd.read_csv(target, sep='\t')
    condition = '+'.join(treated_conditions)
    frame = raw.rename(columns={'chromosome': 'chrom', 'DRF maxval': 'maxval', 'DRF maxval_abs': 'maxval_abs'})
    frame['chrom'] = frame.chrom.astype(str).map({script_name(c): c for c in chroms})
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
             'chrom_spelling': 'as the reference map spells them (the genome table the script loops over)',
             'treated_samples': [o.facts['sample'] for o in treated], 'control_samples': control_labels,
             'selection_is_independent_validation': False,
             'peak_rule': 'maxval is the signed mean DRF of the treated group at the bin of largest absolute mean over '
                          'the script\'s pandas label slice start:end, which includes the bin that starts at the segment end'}
    path = write_table(ctx, 'result/reference_drf_custardpy/segments.parquet', frame, facts, tsv=True)
    return outputs({'segments': path}, facts={'segments': facts},
                   stats={'n_segments': len(frame), 'container_command': commands,
                          'treated_samples': len(treated), 'control_samples': len(control),
                          **({'effective_params': {'normalization': script_type}} if script_type != norm else {})})

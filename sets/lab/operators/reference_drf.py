"""CustardPy reference-relative DRF, with bounded dense tiles of sparse cis maps."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from ._common import COORDS, one, outputs, write_table
from . import _chromnames, _juicer
from ._drf_tiles import drf_values

METRIC = 'custardpy_reference_drf'
SOURCE = 'CustardPy 32ec0351dcce0dd92c1c38da42970bea58958040'


def open_map(obj, operator, ctx=None, normalization=None, *, fast_gzip=False):
    """The map as the DRF operators read it: a cooler, or a DenseMap for Juicer dense matrices (CustardPy's own input
    format, normalized as the registry says) and for a .hic, dumped in the image with `normalization` (VC_SQRT by
    default: the vector custardpy_differential_DRF reads, --type VC_SQRT in Nakato 2023 Methods), so the native route
    reads the same matrix as the script."""
    if _juicer.format_of(obj) in (_juicer.DENSE, _juicer.HIC):
        return _juicer.DenseMap(obj, ctx, normalization, fast_gzip=fast_gzip)
    _juicer.require_cooler(obj, operator, also=(_juicer.DENSE, _juicer.HIC))
    return cooler.Cooler(obj.uri)


def prepared_reference(rclr, inputs):
    """Attach a matching bundle while keeping the reference's original format and facts."""
    prepared = inputs.get('prepared_reference')
    if not prepared or not isinstance(rclr, _juicer.DenseMap) or rclr.format != _juicer.HIC:
        return
    bundle = prepared[0]
    if not bundle.facts['prepared_chromosomes']:
        return
    if (bundle.facts['source_hash'] != rclr.obj.facts['content_hash']
            or bundle.facts['normalization'] != rclr.normalization):
        raise ValueError('prepared DRF reference must match the reference matrix and normalization')
    for chrom, filename in bundle.facts['prepared_chromosomes'].items():
        rclr._dumped[chrom] = bundle.path.parent / filename


def bins_of(clr, chrom):
    return clr.bin_table(chrom) if isinstance(clr, _juicer.DenseMap) else clr.bins().fetch(chrom)[COORDS]


def sizes_of(clr):
    return dict(clr.sizes) if isinstance(clr, _juicer.DenseMap) else {str(c): int(n) for c, n in clr.chromsizes.items()}


def chromosome_pairs(reference, sample, chroms=None, *, from_reference=False):
    """Ordered (reference name, sample name) pairs, with the shared alias and length rules.

    Native DRF starts with the sample's axis unless a scope was supplied. Cosine starts with
    the segment chromosome names, which it resolves against the reference without lengths.
    Keep unresolved names so readers can report a missing chromosome.
    """
    if from_reference:
        names = _chromnames.spell(chroms, reference)
    else:
        names = _chromnames.spell(chroms or sample, reference, sample)
    return list(zip(names, _chromnames.spell(names, sample, reference)))


def same_bins(a, b):
    """Two bin tables of one chromosome, spelled perhaps differently, with the same starts and ends."""
    return len(a) == len(b) and (a.start.to_numpy() == b.start.to_numpy()).all() and (a.end.to_numpy() == b.end.to_numpy()).all()


def image_commands(*maps):
    return {k: v for m in maps if isinstance(m, _juicer.DenseMap) for k, v in m.commands.items()}


def unused(params, maps):
    """The parameters a job did not read: weight on Juicer maps, normalization on coolers and dense matrices."""
    out = {}
    if any(isinstance(m, _juicer.DenseMap) for m in maps):
        out['weight'] = 'Juicer maps are read in their Juicer normalization (' + ', '.join(sorted({m.normalization for m in maps if isinstance(m, _juicer.DenseMap)})) + ')'
    if not any(isinstance(m, _juicer.DenseMap) and m.format == _juicer.HIC for m in maps):
        out['normalization'] = 'read only to dump a .hic; coolers are read as weight says, dense matrices as registered'
    return out


def load_cis(clr, chrom, weight, target):
    """CustardPy RPM sums the complete symmetric cis matrix, including diagonal."""
    if isinstance(clr, _juicer.DenseMap):
        if weight:
            raise ValueError(f'weight={weight!r}: a Juicer dense matrix is normalized as registered ({clr.normalization}) and '
                             'carries no weight column; give weight false')
        return clr.cis(chrom, target)
    if weight is True:
        weight = 'weight'
    mat = clr.matrix(balance=weight or False, sparse=True).fetch(chrom).tocsr().astype(float)
    if np.any(np.isinf(mat.data)) or np.any(mat.data[np.isfinite(mat.data)] < 0):
        raise ValueError('DRF requires nonnegative finite counts (NaN pixels are handled explicitly)')
    total = float(np.nansum(mat.data))
    if not total > 0:
        raise ValueError(f'{chrom} has no positive cis contact sum for RPM normalization')
    mat.data = np.nan_to_num(mat.data, nan=0) * (target / total)
    good = np.ones(mat.shape[0], bool) if not weight else np.isfinite(clr.bins().fetch(chrom)[weight])
    return mat, np.asarray(good), total


def sparse_read(ctx, maps, pairs, params):
    opts, binds = [], []
    for clr in maps:
        if isinstance(clr, _juicer.DenseMap):
            if params['weight']:
                raise ValueError(f"weight={params['weight']!r}: a Juicer map carries no cooler weight column")
            opts.append((str(clr.obj.path), clr.format, clr.normalization))
            binds.append(clr.obj.path)
        else:
            weight = 'weight' if params['weight'] is True else params['weight']
            opts.append((clr.uri, 'cooler', weight))
            binds.append(clr.filename)

    script = Path(__file__).with_name('reference_drf_sparse.py')
    request = ctx.tmp / 'sparse-request.json'
    result = ctx.tmp / 'sparse-result.npz'
    request.write_text(json.dumps(dict(sample=opts[0], reference=opts[1], pairs=pairs,
        resolution=int(maps[0].binsize), drf_range=params['drf_range'], median_size=params['median_size'],
        chunk_bins=params['chunk_bins'], target=params['rpm_target'], cores=ctx.job_cores or ctx.nproc)))
    _, command = ctx.container.run('sparse_tiles', {'script': script, 'request': request, 'result': result},
        read=[script, script.with_name('_drf_tiles.py'), *binds])
    with np.load(result) as tracks:
        return [tuple(tracks[f'{i}_{field}'] for field in ('downstream', 'upstream', 'inside', 'good', 'totals')) for i in range(len(pairs))], command


def supports_sparse(clr):
    if isinstance(clr, _juicer.DenseMap):
        return clr.format == _juicer.HIC
    return clr.binsize is not None and clr.storage_mode == 'symmetric-upper'


def run(ctx, inputs, params):
    obj, ref = one(inputs, 'matrix'), one(inputs, 'reference_matrix')
    norm = params.get('normalization')
    fast_gzip = params.get('dense_gzip_level', 9) == 1
    clr = open_map(obj, 'reference_drf', ctx, norm, fast_gzip=fast_gzip)
    rclr = open_map(ref, 'reference_drf', ctx, norm, fast_gzip=fast_gzip)
    if clr.binsize != rclr.binsize:
        raise ValueError('reference DRF requires the same bin size')
    sizes, rsizes = sizes_of(clr), sizes_of(rclr)
    pairs = chromosome_pairs(rsizes, sizes, params['chroms'])
    missing = sorted(c for c, own in pairs if c not in rsizes or own not in sizes)
    if missing:
        raise ValueError(f'analysed chromosomes absent from sample or reference: {missing} (the sample has '
                         f'{_chromnames.show(sizes, 30)}, the reference {_chromnames.show(rsizes, 30)})')
    use_sparse = params.get('method') == 'sparse_tiles' and all(map(supports_sparse, (clr, rclr)))
    chrom_bins = []
    for chrom, own in pairs:
        bins, rbins = bins_of(clr, own), bins_of(rclr, chrom)
        if not same_bins(bins, rbins):
            raise ValueError('reference DRF requires identical genomic bins')
        chrom_bins.append(rbins.reset_index(drop=True))
    if use_sparse:
        reads = [(own, chrom, len(bins)) for (chrom, own), bins in zip(pairs, chrom_bins)]
        sparse_tracks, sparse_command = sparse_read(ctx, (clr, rclr), reads, params)
    else:
        prepared_reference(rclr, inputs)

    prepare_pair = (not use_sparse and ctx.nproc >= 2 and (ctx.job_cores or ctx.nproc) >= 2
                    and isinstance(clr, _juicer.DenseMap) and isinstance(rclr, _juicer.DenseMap)
                    and clr.format == rclr.format == _juicer.HIC
                    and obj.facts['sample'] != ref.facts['sample'] and not params['weight'])
    pieces, scales = [], {}
    for i, ((chrom, own), bins) in enumerate(zip(pairs, chrom_bins)):
        if use_sparse:
            down, up, inside, good, (total, rtotal) = sparse_tracks[i]
        else:
            if prepare_pair and chrom not in rclr._dumped:
                # The temporary dense files have separate paths. Reductions keep their original order.
                with ThreadPoolExecutor(2) as pool:
                    sample_dump = pool.submit(clr.dense_path, own)
                    rclr.dense_path(chrom)
                    sample_dump.result()
            mat, good, total = load_cis(clr, own, params['weight'], params['rpm_target'])
            rmat, rgood, rtotal = load_cis(rclr, chrom, params['weight'], params['rpm_target'])
            down, up, inside = drf_values(mat, rmat, clr.binsize, params['drf_range'],
                                         params['median_size'], params['chunk_bins'])
            good = good & rgood
        valid = inside & good
        values = down-up
        # Keep exact source edge zeros as readings, but never count them as screened evidence.
        if params['endpoint_policy'] == 'nan':
            values[~inside] = np.nan
        values[~good] = np.nan
        frame = bins.assign(sample=obj.facts['sample'], condition=obj.facts.get('condition'),
            replicate=obj.facts.get('replicate'), feature_id=chrom+':'+bins.start.astype(str)+'-'+bins.end.astype(str),
            set_id='', common_support_id='', region_id=chrom, metric=METRIC, value=values,
            downstream=down, upstream=up, evaluable=valid, n_valid=np.where(valid, 2*(int(params['drf_range'][1]/clr.binsize)-int(params['drf_range'][0]/clr.binsize)), 0),
            n_total=2*(int(params['drf_range'][1]/clr.binsize)-int(params['drf_range'][0]/clr.binsize)))
        pieces.append(frame)
        scales[chrom] = {'sample_sum': total, 'reference_sum': rtotal, 'target': params['rpm_target']}
    frame = pd.concat(pieces, ignore_index=True)
    facts = {**obj.facts, 'metric': METRIC, 'reference_sample': ref.facts['sample'],
        'reference_object': ref.object_id, 'method': SOURCE, 'normalization': scales,
        'drf_range': params['drf_range'], 'median_size': params['median_size'],
        'endpoint_policy': params['endpoint_policy'],
        'chrom_spelling': 'as the reference matrix spells them; each map read under its own name',
        'matrix_read': {s: (
            f'Juicer {m.normalization} ' + (('hictkpy sparse tiles' if use_sparse else 'dump of the .hic')
                if m.format == _juicer.HIC else 'dense matrices')
            if isinstance(m, _juicer.DenseMap) else f"cooler, weight {params['weight']}" + (" (hictkpy sparse tiles)" if use_sparse else ""))
            for s, m in ((obj.facts['sample'], clr), (ref.facts['sample'], rclr))}, 'invalid_policy': 'NaN pixels zero before log/filter; bad central weighted bins unestimable',
        'measured_samples': [obj.facts['sample']], 'members': obj.facts.get('members', []),
        'source_samples': obj.facts.get('source_samples', []), 'pooled': obj.facts.get('pooled', False),
        'biological_replicate_status': obj.facts.get('biological_replicate_status')}
    dest = 'result/reference_drf/' + obj.facts['sample'] + '/'
    (ctx.staging / dest).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, dest+'values.parquet', frame, facts, tsv=True)
    commands = {'sparse_tiles': sparse_command} if use_sparse else image_commands(clr, rclr)
    return outputs({'values': path}, facts={'values': facts}, stats={'n_bins': len(frame),
        'n_evaluable': int(frame.evaluable.sum()), 'normalization': scales,
        **({'container_commands': commands} if commands else {}),
        **({'effective_params': {'weight': 'weight'}} if params['weight'] is True else {}),
        **({'unused_params': unused(params, (clr, rclr))} if unused(params, (clr, rclr)) else {})})

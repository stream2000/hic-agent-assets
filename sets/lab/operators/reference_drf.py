"""CustardPy reference-relative DRF, with bounded dense tiles of sparse cis maps."""
import cooler
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from ._common import COORDS, one, outputs, write_table
from . import _juicer

METRIC = 'custardpy_reference_drf'
SOURCE = 'CustardPy 32ec0351dcce0dd92c1c38da42970bea58958040'


def validate_range(resolution, drf_range, smooth):
    lo, hi = drf_range
    first, last = int(lo / resolution) + 1, int(hi / resolution)
    if lo < 0 or lo >= hi or first > last:
        raise ValueError('drf_range must contain at least one positive bin offset')
    if smooth < 1 or smooth % 2 != 1:
        raise ValueError('median_size must be a positive odd integer')
    return first, last


def open_map(obj, operator):
    """The map as the DRF operators read it: a cooler, or a DenseMap for Juicer dense matrices (CustardPy's own input
    format, here already VC_SQRT or whatever the registry says). A .hic is not read here (reference_drf_custardpy
    dumps it in the image)."""
    if _juicer.format_of(obj) == _juicer.DENSE:
        return _juicer.DenseMap(obj)
    _juicer.require_cooler(obj, operator, also=(_juicer.DENSE,))
    return cooler.Cooler(obj.uri)


def bins_of(clr, chrom):
    return clr.bin_table(chrom) if isinstance(clr, _juicer.DenseMap) else clr.bins().fetch(chrom)[COORDS]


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


def relative_tile(sample, reference, rows, cols, smooth):
    """Two-stage filtering. Caller supplies >=2 radii of halo around needed pixels."""
    ref = median_filter(np.log1p(reference[rows, cols].toarray()), size=smooth, mode='reflect')
    return median_filter(np.log1p(sample[rows, cols].toarray()) - ref, size=smooth, mode='reflect')


def drf_values(sample, reference, resolution, drf_range, median_size=3, chunk_bins=128):
    first, last = validate_range(resolution, drf_range, median_size)
    n = sample.shape[0]
    if reference.shape != sample.shape:
        raise ValueError('sample and reference cis matrices must share the same bins')
    if chunk_bins < 1:
        raise ValueError('chunk_bins must be positive')
    downstream, upstream = np.zeros(n), np.zeros(n)
    halo = 2 * (median_size // 2)
    for start in range(last, n - last, chunk_bins):
        end = min(start + chunk_bins, n - last)
        r0, r1 = max(0, start - halo), min(n, end + halo)
        c0, c1 = max(0, start - last - halo), min(n, end + last + halo)
        # Source downstream uses M[i+k,i], upstream M[i,i-k]. Symmetric inputs
        # and symmetric filtering permit reading both from one row-oriented tile.
        tile = relative_tile(sample, reference, slice(r0, r1), slice(c0, c1), median_size)
        for i in range(start, end):
            downstream[i] = tile[i-r0, i+first-c0:i+last+1-c0].mean()
            upstream[i] = tile[i-r0, i-last-c0:i-first+1-c0].mean()
    inside = (np.arange(n) >= last) & (np.arange(n) < n-last)
    return downstream, upstream, inside


def run(ctx, inputs, params):
    obj, ref = one(inputs, 'matrix'), one(inputs, 'reference_matrix')
    clr, rclr = open_map(obj, 'reference_drf'), open_map(ref, 'reference_drf')
    if clr.binsize != rclr.binsize:
        raise ValueError('reference DRF requires the same bin size')
    chroms = params['chroms'] or clr.chromnames
    missing = set(chroms) - set(clr.chromnames) | set(chroms) - set(rclr.chromnames)
    if missing:
        raise ValueError(f'analysed chromosomes absent from sample or reference: {sorted(missing)}')
    pieces, scales = [], {}
    for chrom in chroms:
        bins, rbins = bins_of(clr, chrom), bins_of(rclr, chrom)
        if not bins.reset_index(drop=True).equals(rbins.reset_index(drop=True)):
            raise ValueError('reference DRF requires identical genomic bins')
        mat, good, total = load_cis(clr, chrom, params['weight'], params['rpm_target'])
        rmat, rgood, rtotal = load_cis(rclr, chrom, params['weight'], params['rpm_target'])
        down, up, inside = drf_values(mat, rmat, clr.binsize, params['drf_range'],
                                     params['median_size'], params['chunk_bins'])
        valid = inside & good & rgood
        values = down-up
        # Keep exact source edge zeros as readings, but never count them as screened evidence.
        if params['endpoint_policy'] == 'nan':
            values[~inside] = np.nan
        values[~good | ~rgood] = np.nan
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
        'endpoint_policy': params['endpoint_policy'], 'invalid_policy': 'NaN pixels zero before log/filter; bad central weighted bins unestimable',
        'measured_samples': [obj.facts['sample']], 'members': obj.facts.get('members', []),
        'source_samples': obj.facts.get('source_samples', []), 'pooled': obj.facts.get('pooled', False),
        'biological_replicate_status': obj.facts.get('biological_replicate_status')}
    dest = 'result/reference_drf/' + obj.facts['sample'] + '/'
    (ctx.staging / dest).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, dest+'values.parquet', frame, facts, tsv=True)
    return outputs({'values': path}, facts={'values': facts}, stats={'n_bins': len(frame),
        'n_evaluable': int(frame.evaluable.sum()), 'normalization': scales,
        **({'effective_params': {'weight': 'weight'}} if params['weight'] is True else {}),
        **({'unused_params': {'weight': f'Juicer dense matrices are normalized as registered ({clr.normalization})'}}
           if isinstance(clr, _juicer.DenseMap) else {})})

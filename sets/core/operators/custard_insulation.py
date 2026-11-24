"""insulation, method custardpy_image: the CustardPy image's own InsulationScore.py (calceach: log1p of the crossing
rectangle mean over the chromosome mean), one chromosome at a time, on the Juicer dense matrix the lab pipeline reads.
One window or a list (the multi-scale score): one track per window in one table, window_bp on every row.

- Juicer dense matrices: the registered file of each chromosome.
- .hic: dumped in the image with CustardPy's own two commands (makeMatrix_intra.sh :67 and :73).
- cooler: the same matrix made here from the cooler's raw counts. The lab score reads VC_SQRT (Nakato 2023 Methods),
  which a cooler does not carry (cooler balance writes ICE). VC_SQRT is computed as juicer_tools computes it: the row
  sums of the chromosome's intra matrix, their square roots v, and O_ij / (v_i v_j), 0.0 where v is 0 (Juicer leaves
  those pixels out of the dump and the dense step writes 0.0). The scale Juicer gives its vector is not reproduced:
  InsulationScore.py rescales the matrix to a fixed total and calceach divides by the chromosome mean, so the score
  does not depend on it. On a lab map's chr21 at 25 kb this matrix equals the .hic's VC_SQRT dump up to that
  scale (max relative 1.2e-7, the dump's float precision) and the score to 4.6e-9. Another normalization from a cooler is refused: KR and SCALE are Juicer's iterative
  solvers, not a formula of the counts."""
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from scipy import sparse

from ._common import one, output, write_table
from . import _juicer

METHOD = 'CustardPy.calceach.log1p_cross_mean'
IMAGE_STEP = 100000   # InsulationScore.py computes windows of 100 kb to 1 Mb in steps of 100 kb (MultiInsulationScore)
FROM_COOLER = ('VC_SQRT',)
ROWS = 512            # rows of the dense text matrix written at a time
MULTI = Path(__file__).with_name('custard_multi_insulation.py')   # several windows from one pass of the program


def bins_of(sizes, resolution, chrom):
    starts = np.arange(0, sizes[chrom], resolution)
    return pd.DataFrame({'chrom': chrom, 'start': starts, 'end': np.minimum(starts + resolution, sizes[chrom])})


def track_rows(bins, scores, window_bins):
    """One chromosome's track from a CustardPy score vector: value is the score where the bin is inside the chromosome
    edges (window bins from either end) and finite; source_value keeps the program's own number (0 at the edges)."""
    n = len(bins)
    idx = np.arange(n)
    inside = (idx >= window_bins) & (idx + window_bins < n)
    valid = inside & np.isfinite(scores)
    reason = np.where(~inside, 'chromosome_edge', np.where(~np.isfinite(scores), 'nonfinite_crossing', ''))
    return bins.assign(value=np.where(valid, scores, np.nan), source_value=scores, evaluable=valid, unavailable_reason=reason)


def vc_sqrt(counts):
    """juicer_tools' VC_SQRT of one chromosome's symmetric raw intra matrix (sparse), up to Juicer's scale factor."""
    v = np.sqrt(np.asarray(counts.sum(axis=1)).ravel())
    inv = np.zeros_like(v)
    inv[v > 0] = 1.0 / v[v > 0]
    return sparse.diags(inv) @ counts @ sparse.diags(inv)


def cooler_dense(obj, chrom, norm, path):
    """The Juicer dense text matrix (first row and column the bin starts) of one chromosome of a cooler, `norm` made
    from its raw counts; written a block of rows at a time."""
    if norm not in FROM_COOLER:
        raise ValueError(f"the cooler of {obj.facts.get('sample')} has no Juicer {norm} vector and {norm} cannot be "
                         f"made from its counts here (KR and SCALE are juicer_tools' iterative solvers); from a cooler "
                         f"this method makes {', '.join(FROM_COOLER)} (juicer_tools' formula on the raw counts). Register "
                         f"the sample's .hic or its Juicer dense dumps for {norm}")
    clr = cooler.Cooler(obj.uri)
    counts = clr.matrix(balance=False, sparse=True).fetch(chrom).tocsr().astype(float)
    mat = vc_sqrt(counts).tocsr()
    starts = clr.bins().fetch(chrom)['start'].to_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as handle:
        handle.write('\t' + '\t'.join(map(str, starts)) + '\n')
        for lo in range(0, len(starts), ROWS):
            block = mat[lo:lo + ROWS].toarray()
            pd.DataFrame(block, index=starts[lo:lo + ROWS]).to_csv(handle, sep='\t', header=False)
    return path


def _chromosome(ctx, obj, chrom, res, windows, norm, commands, several):
    """InsulationScore.py of the image on one chromosome's dense matrix; returns {window: bedGraph table}. One window
    runs the program itself; a list runs its own functions once (custard_multi_insulation.py), one bedGraph per window."""
    made = None
    fmt = _juicer.format_of(obj)
    if fmt == _juicer.DENSE:
        matrix = _juicer.dense_file(obj, chrom)
    elif fmt == _juicer.HIC:
        matrix, dump_commands = _juicer.make_dense(ctx, obj, chrom, norm, ctx.tmp / 'dense' / chrom)
        commands.update(dump_commands)
        made = matrix
    else:
        matrix = made = cooler_dense(obj, chrom, norm, ctx.tmp / 'dense' / chrom / f'observed.{norm}.matrix')
    prefix = ctx.tmp / 'insulation' / chrom / 'Insulation'
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fields = dict(matrix=matrix, prefix=prefix, chrom=chrom, resolution=res)
    if several:
        fields.update(script=MULTI, windows=','.join(map(str, windows)))
        log, command = ctx.container.run('multi_insulation', fields, read=[matrix, MULTI.parent],
                                         log_name=f'insulation.{chrom}')
        commands['multi_insulation'] = command
        outs = {w: prefix.with_name(prefix.name + f'.w{w}.{res}.bedGraph') for w in windows}
    else:
        log, command = ctx.container.run('insulation', dict(fields, window=windows[0]), read=[matrix],
                                         log_name=f'insulation.{chrom}')
        commands['insulation'] = command
        outs = {windows[0]: prefix.with_name(prefix.name + f'.{res}.bedGraph')}
    missing = [p.name for p in outs.values() if not p.exists()]
    if missing:
        raise ctx.container.error(f'InsulationScore.py wrote no {", ".join(missing)} for {chrom}', log)
    if made is not None:
        made.unlink(missing_ok=True)
    return {w: pd.read_csv(p, sep='\t', header=None, names=['chrom', 'start', 'end', 'value']) for w, p in outs.items()}


def sizes_of(obj):
    if _juicer.format_of(obj) == 'cooler':
        clr = cooler.Cooler(obj.uri)
        return dict(zip(clr.chromnames, map(int, clr.chromsizes))), int(clr.binsize)
    return _juicer.chrom_sizes(obj), _juicer.resolution(obj)


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    fmt = _juicer.format_of(obj)
    sizes, res = sizes_of(obj)
    window = params['window']
    several = isinstance(window, list)
    windows = sorted({int(w) for w in window}) if several else [int(window)]
    if not windows:
        raise ValueError('insulation needs at least one window')
    wrong = [w for w in windows if w % IMAGE_STEP or not IMAGE_STEP <= w <= 10 * IMAGE_STEP or w % res]
    if wrong:
        raise ValueError(f'InsulationScore.py computes windows that are multiples of {IMAGE_STEP} bp up to {10 * IMAGE_STEP} bp '
                         f'and a whole number of bins; window={wrong[0] if len(wrong) == 1 else wrong}, bin {res}')
    norm = params['normalization'] if fmt == 'cooler' else _juicer.normalization_of(obj, params['normalization'])
    wanted = params['chroms'] or list(sizes)
    if set(wanted) - set(sizes):
        raise ValueError('requested chromosome absent from matrix')
    frames, commands = [], {}
    for chrom in wanted:
        bins = bins_of(sizes, res, chrom)
        for w, table in _chromosome(ctx, obj, chrom, res, windows, norm, commands, several).items():
            if len(table) != len(bins) or not (table.start.to_numpy() == bins.start.to_numpy()).all():
                raise ValueError(f'InsulationScore.py gave {len(table)} bins for {chrom}, the map has {len(bins)}')
            frames.append(track_rows(bins, table.value.to_numpy(float), w // res).assign(window_bp=w))
    frame = pd.concat(frames, ignore_index=True)
    dense_from = {'cooler': f'{norm} made from the cooler raw counts (juicer_tools VC_SQRT formula)',
                  _juicer.DENSE: 'registered Juicer dense matrices', _juicer.HIC: f'juicer_tools dump observed {norm}'}[fmt]
    facts = dict(obj.facts, method=METHOD, window=windows if several else windows[0], weight=None, score_method='custardpy_image',
                 implementation='CustardPy image InsulationScore.py', matrix_normalization=norm, dense_from=dense_from,
                 image_commands=commands,
                 normalization='log1p(crossing rectangle mean / chromosome mean including zero edges)',
                 source_commit='32ec0351dcce0dd92c1c38da42970bea58958040')
    return output('track', write_table(ctx, 'custard_insulation.parquet', frame, facts), facts=facts,
                  stats={'n_bins': len(frame), 'n_evaluable': int(frame.evaluable.sum()), 'container_commands': commands})

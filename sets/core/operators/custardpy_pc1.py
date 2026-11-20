"""compartment_call with method=custardpy_juicer: the lab's Juicer PC1, CustardPy's own steps run in its image.

What CustardPy 3.5.1 does for a .hic (juicer_map pipeline: custardpy_process_hic -> makeEigen.sh, per whole chromosome):
    juicertools.sh dump observed <norm> <hic> chrN chrN BP <res> <txt>          (makeMatrix_intra.sh:67)
    convert_JuicerDump_to_dense.py <txt> <matrix.gz> <genometable> chrN chrN -r <res>   (makeMatrix_intra.sh:73)
    h1d one PC1 <matrix.gz> <res> chrN -p geneDensity.txt -o <prefix>            (makeEigen.sh:56)
This file runs exactly those three in the image (registration `container.commands`), except that h1d is given no
`-p`: h1d would orient the sign by gene density, and here the sign is set by the library's one rule, GC (the same
rule compartment_call applies to cooltools E1; the pc1_orientation check follows). It then builds the same
pc1_track as the cooltools path. h1d writes only PC1, so E2 and E3 are empty.

Three kinds of input give the same track:
- a .hic (the `hic` input, or a `matrix` object registered from a .hic): the three commands;
- a Juicer dense matrix (a `matrix` object of format juicer_dense: the registered file of each chromosome is what
  convert_JuicerDump_to_dense.py writes, makeMatrix_intra.sh:73): the dump and the dense step are already done, so only
  the third command, h1d one PC1, runs, on the registered file as it is (read-only)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import _juicer
from ._common import COORDS, data_chroms
from ._limits import DataUnavailable

# makeEigen.sh:100 leaves these out; with an empty `chroms` so does this action.
SKIPPED_BY_CUSTARDPY = ('chrY', 'chrM', 'chrMT')
PARALLEL_CHROMOSOMES = 4   # dump + dense matrix + PCA of one chromosome; see the registration's settings


DEFAULT_HIC_NORMALIZATION = 'SCALE'   # custardpy_process_hic -n default, which makeMatrix_intra.sh and makeEigen.sh follow


class Source:
    """What the PC1 is read from: `kind` is `hic` (dump, dense and PC1 run) or `dense` (a registered Juicer dense matrix:
    only the PC1 command runs); `obj` is the object whose facts name the sample; `matrix` the object whose bins the
    track takes (None when there is none beside a .hic)."""

    def __init__(self, kind, obj, matrix, resolution, norm):
        self.kind, self.obj, self.matrix, self.resolution, self.norm = kind, obj, matrix, resolution, norm


def pick_inputs(inputs, params):
    """A Source, or the reason this sample cannot have one."""
    hics, matrices = inputs.get('hic') or [], inputs.get('matrix') or []
    sample = next((o.facts.get('sample') for o in [*hics, *matrices] if o.facts.get('sample')), None)
    if params['view'] != 'chrom':
        raise ValueError(f"method=custardpy_juicer computes PC1 per whole chromosome, as CustardPy makeEigen.sh does, "
                         f"so view must be chrom, not {params['view']!r}: set view=\"chrom\" (or use method=cooltools)")
    if params.get('axis', 'E1') != 'E1':
        raise ValueError('method=custardpy_juicer gives only PC1 (h1d one PC1), so axis must be E1: there is no second '
                         'eigenvector to take the GC axis from (use method=cooltools for axis=gc)')
    if params.get('backend', 'library') != 'library':
        raise ValueError('method=custardpy_juicer computes PC1 itself and cannot read a product: backend must be library')
    wanted = params.get('normalization')
    matrix_format = _juicer.format_of(matrices[0]) if matrices else None
    if not hics and matrix_format == _juicer.DENSE:
        # the dump and the dense step of CustardPy are already done: the registered file is makeMatrix_intra.sh's output
        obj = matrices[0]
        resolution = _juicer.resolution(obj)
        if params.get('resolution') not in (None, resolution):
            raise ValueError(f"the Juicer dense matrices of {obj.facts['sample']} are at {resolution} bp; resolution="
                             f"{params['resolution']} was asked")
        return Source('dense', obj, obj, resolution, _juicer.normalization_of(obj, wanted))
    if not hics and matrix_format == _juicer.HIC:
        # a sample registered with only its .hic: the matrix object points at the .hic
        obj = matrices[0]
        resolution = int(params.get('resolution') or _juicer.resolution(obj))
        norm = wanted or DEFAULT_HIC_NORMALIZATION
        if norm not in obj.facts['normalizations']:
            raise ValueError(f"the .hic of {obj.facts['sample']} has no normalization {norm}; registered: {obj.facts['normalizations']}")
        return Source('hic', obj, obj, resolution, norm)
    if len(hics) != 1:
        # No .hic: a sample registered with only a cooler/mcool, or a map made here from one (a depth draw, a half, a
        # pooled map), which has no .hic. Stated, not replaced by a cooler computation (that would be another method).
        raise DataUnavailable(
            f"method=custardpy_juicer needs the Juicer .hic of {'sample ' + sample if sample else 'the sample'}, and none is "
            "bound to this step: the sample is registered with only a cooler/mcool (files.hic missing), or this is a map "
            "made here from a cooler (equal-depth draw, half, pooled reference), which has no .hic. Register the .hic, or "
            "use method=cooltools")
    obj = hics[0]
    if matrices and matrices[0].facts.get('sample') != obj.facts.get('sample'):
        raise ValueError(f"the .hic of {obj.facts.get('sample')} is bound beside the matrix of {matrices[0].facts.get('sample')}: "
                         'both must be the same sample')
    resolution = params.get('resolution')
    if resolution is None and matrices:
        resolution = matrices[0].facts['binning']['bin_size']
    if resolution is None:
        raise ValueError('method=custardpy_juicer needs a resolution: give resolution, or bind the matrix whose bin size to use')
    resolution = int(resolution)
    if resolution not in obj.facts['resolutions']:
        raise ValueError(f"the .hic of {obj.facts['sample']} has no resolution {resolution}; registered: {obj.facts['resolutions']}")
    norm = wanted or DEFAULT_HIC_NORMALIZATION
    if norm not in obj.facts['normalizations']:
        raise ValueError(f"the .hic of {obj.facts['sample']} has no normalization {norm}; registered: {obj.facts['normalizations']}")
    return Source('hic', obj, matrices[0] if matrices else None, resolution, norm)


def view_of(obj, params):
    """The chrom view on the .hic's own chromosomes (its header lengths), as chrom_view gives it for a cooler."""
    sizes = data_chroms(obj)
    if not sizes:
        raise ValueError(f"the .hic of {obj.facts.get('sample')} has no chromosome lengths in its registered facts (reference.chroms)")
    sizes = dict(sizes)
    chosen = params['chroms'] or [c for c in sizes if c not in SKIPPED_BY_CUSTARDPY]
    missing = [c for c in chosen if c not in sizes]
    if missing:
        raise ValueError(f"the .hic of {obj.facts['sample']} has no chromosome {missing}; it has {list(sizes)}")
    return pd.DataFrame([(c, 0, sizes[c], c) for c in chosen], columns=COORDS + ['name']), sizes


def _one_chromosome(ctx, source, chrom, genometable, fields):
    """CustardPy's commands for one chromosome (dump, dense matrix, PC1 for a .hic; PC1 alone for a dense matrix); the
    dense matrix and the dump made here are deleted once read."""
    base = ctx.tmp / 'pc1' / chrom
    base.mkdir(parents=True, exist_ok=True)
    dense = source.kind == 'dense'
    matrix = _juicer.dense_file(source.obj, chrom) if dense else base / 'observed.matrix.gz'
    fields = dict(fields, chrom=chrom, dump=base / 'dump.txt', matrix=matrix, prefix=base / 'eigen')
    read = [matrix] if dense else [source.obj.path]
    logs = []
    for name in (('pc1',) if dense else ('dump', 'dense', 'pc1')):
        log, command = ctx.container.run(name, fields, read=read, log_name=f'{name}.{chrom}')
        text = log.read_text(errors='replace')
        if 'java.lang.OutOfMemoryError' in text:
            raise ctx.container.error(f'{name} of {chrom} ran out of Java heap (OutOfMemoryError in the log, the dump is incomplete)', log)
        logs.append((name, command))
        if name == 'dump' and not fields['dump'].exists():
            raise ctx.container.error(f'juicer_tools dump wrote no file for {chrom}', log)
        if name == 'dump' and fields['dump'].stat().st_size == 0:
            raise ctx.container.error(f"juicer_tools dump of {chrom} is empty: the .hic has no {source.norm}-normalized contacts there at {source.resolution} bp", log)
        if name == 'dense':
            fields['dump'].unlink()
        if name == 'pc1' and not dense:
            fields['matrix'].unlink()
    bedgraph = base / 'eigen.bedGraph'
    if not bedgraph.exists():
        raise ctx.container.error(f'h1d one PC1 wrote no bedGraph for {chrom}', log)
    table = pd.read_csv(bedgraph, sep='\t', header=None, names=['chrom', 'start', 'end', 'E1'])
    return table, dict(logs)


def compute(ctx, source, view, sizes, n_eigs):
    """The unsigned PC1 of every region of the view, as one table (chrom, start, end, E1.. with E2.. empty), and the
    commands as run in the image. Rows are the bins of a cooler on the same chromosomes: bins of `resolution` from 0, the
    last one cut at the chromosome's end."""
    resolution = source.resolution
    genometable = ctx.tmp / 'genometable.txt'
    genometable.write_text(''.join(f'{c}\t{n}\n' for c, n in sizes.items()))
    fields = dict(hic=source.obj.path, normalization=source.norm, resolution=resolution, genometable=genometable)
    chroms = list(view.chrom)
    workers = max(1, min(ctx.nproc, PARALLEL_CHROMOSOMES, len(chroms)))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda c: _one_chromosome(ctx, source, c, genometable, fields), chroms))
    frames = []
    for chrom, (table, _) in zip(chroms, results):
        length = sizes[chrom]
        # h1d makes int(length / resolution) + 1 bins: one empty bin past the end when the length is a multiple.
        table = table.loc[table.start.lt(length)].copy()
        table['start'] = table.start.astype(np.int32)
        starts = np.arange(0, length, resolution)
        if len(table) != len(starts) or not table.start.to_numpy().astype(np.int64).tolist() == starts.tolist():
            raise ValueError(f'h1d PC1 of {chrom} has {len(table)} bins, not the {len(starts)} bins of {length} bp at {resolution} bp')
        table['end'] = np.minimum(table.start.astype(np.int64) + resolution, length).astype(np.int32)
        frames.append(table)
    track = pd.concat(frames, ignore_index=True)
    # the dtype of a cooler's bins table, as the cooltools track has it (the chromosomes of the file, in its order)
    track['chrom'] = pd.Categorical(track.chrom.astype(str), categories=list(sizes), ordered=True)
    for i in range(1, n_eigs):
        track[f'E{i + 1}'] = np.nan
    commands = results[0][1]
    return track[COORDS + [f'E{i + 1}' for i in range(n_eigs)]], commands

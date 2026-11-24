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
from pathlib import Path

import numpy as np
import pandas as pd

from . import _chromnames, _juicer
from ._common import COORDS, data_chroms
from ._limits import DataUnavailable

# makeEigen.sh:100 leaves these out; with an empty `chroms` so does this action. Matched by chromosome key
# (_chromnames.key), so an unprefixed .hic's Y, M and MT are left out as chrY, chrM and chrMT are.
SKIPPED_BY_CUSTARDPY = ('chrY', 'chrM', 'chrMT')
_SKIPPED_KEYS = {_chromnames.key(c) for c in SKIPPED_BY_CUSTARDPY}
# h1d CompartmentPC1.getPC1 fits PCA(n_components=5) to the Pearson matrix of the bins whose O/E row is not all zero
# (calculateMetrics.py:342-366 in the image); with fewer such bins scikit-learn stops it (one bin: "Expected 2D array,
# got scalar array"). A chromosome with fewer bins, or fewer bins with contacts, has no h1d PC1: its E1 is NaN, as the
# cooltools path gives where it has no eigenvector, and the reason goes into the track facts (e1_not_computed).
H1D_MIN_BINS = 5


# The h1d call goes through this small file (bound read-only into the image): h1d 0.2.10's own CLI with makeExpect's matrix
# mean computed once instead of at every test of its smoothing loop. Same computation, different implementation: see the
# file and compartment_call's reference (differs).
H1D_EXPECT_ONCE = Path(__file__).with_name('h1d_expect_once.py')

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
    chosen = params['chroms'] or [c for c in sizes if _chromnames.key(c) not in _SKIPPED_KEYS]
    missing = [c for c in chosen if c not in sizes]
    if missing:
        raise ValueError(f"the .hic of {obj.facts['sample']} has no chromosome {missing}; it has {list(sizes)}")
    return pd.DataFrame([(c, 0, sizes[c], c) for c in chosen], columns=COORDS + ['name']), sizes


def _bins_with_contacts(dump, enough):
    """How many bins of a juicer_tools dump (bin1 start, bin2 start, value per line) have a finite nonzero contact, read
    until `enough` are seen: those are the rows h1d keeps (an O/E row is all zero exactly where the observed row is)."""
    seen = set()
    with open(dump) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                value = float(parts[2])
            except ValueError:
                continue
            if np.isfinite(value) and value != 0:
                seen.update(parts[:2])
                if len(seen) >= enough:
                    break
    return len(seen)


def _no_pc1(chrom, length, resolution):
    """The rows of a chromosome without an h1d PC1: its bins, E1 NaN."""
    starts = np.arange(0, length, resolution)
    return pd.DataFrame({'chrom': chrom, 'start': starts, 'end': starts + resolution, 'E1': np.nan})


def _one_chromosome(ctx, source, chrom, genometable, fields, length):
    """CustardPy's commands for one chromosome (dump, dense matrix, PC1 for a .hic; PC1 alone for a dense matrix); the
    dense matrix and the dump made here are deleted once read. Returns the table, the commands run and, where h1d
    cannot make a PC1 (fewer than H1D_MIN_BINS bins, or bins with contacts), the reason instead of running it."""
    resolution = source.resolution
    n_bins = -(-length // resolution)
    if n_bins < H1D_MIN_BINS:
        return _no_pc1(chrom, length, resolution), {}, (
            f'{n_bins} bin{"s" if n_bins != 1 else ""} of {resolution} bp ({length} bp): h1d one PC1 needs at least '
            f'{H1D_MIN_BINS} (its PCA takes 5 components), so E1 is NaN here')
    base = ctx.tmp / 'pc1' / chrom
    base.mkdir(parents=True, exist_ok=True)
    dense = source.kind == 'dense'
    matrix = _juicer.dense_file(source.obj, chrom) if dense else base / 'observed.matrix.gz'
    fields = dict(fields, chrom=chrom, dump=base / 'dump.txt', matrix=matrix, prefix=base / 'eigen', h1d_expect_once=H1D_EXPECT_ONCE)
    read = [matrix if dense else source.obj.path, H1D_EXPECT_ONCE]
    logs = []
    for name in (('pc1',) if dense else ('dump', 'dense', 'pc1')):
        log, command = ctx.container.run(name, fields, read=read, log_name=f'{name}.{chrom}')
        text = log.read_text(errors='replace')
        if 'java.lang.OutOfMemoryError' in text:
            raise ctx.container.error(f'{name} of {chrom} ran out of Java heap (OutOfMemoryError in the log, the dump is incomplete)', log)
        logs.append((name, command))
        if name == 'dump' and not fields['dump'].exists():
            raise ctx.container.error(f'juicer_tools dump wrote no file for {chrom}', log)
        if name == 'dump':
            with_contacts = _bins_with_contacts(fields['dump'], H1D_MIN_BINS)
            if with_contacts < H1D_MIN_BINS:
                fields['dump'].unlink()
                return _no_pc1(chrom, length, resolution), dict(logs), (
                    f'the {source.norm}-normalized dump at {resolution} bp has {with_contacts} bin'
                    f'{"s" if with_contacts != 1 else ""} with contacts: h1d one PC1 needs at least {H1D_MIN_BINS} '
                    '(its PCA takes 5 components), so E1 is NaN here')
        if name == 'dense':
            fields['dump'].unlink()
        if name == 'pc1' and not dense:
            fields['matrix'].unlink()
    bedgraph = base / 'eigen.bedGraph'
    if not bedgraph.exists():
        raise ctx.container.error(f'h1d one PC1 wrote no bedGraph for {chrom}', log)
    table = pd.read_csv(bedgraph, sep='\t', header=None, names=['chrom', 'start', 'end', 'E1'])
    return table, dict(logs), None


def compute(ctx, source, view, sizes, n_eigs):
    """The unsigned PC1 of every region of the view, as one table (chrom, start, end, E1.. with E2.. empty), the
    commands as run in the image, and {chromosome: reason} for those h1d cannot make a PC1 of (E1 NaN there). Rows are
    the bins of a cooler on the same chromosomes: bins of `resolution` from 0, the last one cut at the chromosome's end.
    When no chromosome of the view has a PC1 the step stops, with the reasons."""
    resolution = source.resolution
    genometable = ctx.tmp / 'genometable.txt'
    genometable.write_text(''.join(f'{c}\t{n}\n' for c, n in sizes.items()))
    fields = dict(hic=source.obj.path, normalization=source.norm, resolution=resolution, genometable=genometable)
    chroms = list(view.chrom)
    workers = max(1, min(ctx.nproc, ctx.job_cores or 4, len(chroms)))
    work_order = sorted(chroms, key=sizes.__getitem__, reverse=True)
    with ThreadPoolExecutor(workers) as pool:
        by_chrom = dict(zip(work_order, pool.map(
            lambda c: _one_chromosome(ctx, source, c, genometable, fields, sizes[c]), work_order)))
    results = [by_chrom[chrom] for chrom in chroms]
    not_computed = {chrom: reason for chrom, (_, _, reason) in zip(chroms, results) if reason}
    if len(not_computed) == len(chroms):
        raise DataUnavailable(
            f"no chromosome of the .hic of {source.obj.facts.get('sample')} has an h1d PC1 at {resolution} bp ("
            + '; '.join(f'{c}: {r}' for c, r in not_computed.items()) + ')')
    frames = []
    for chrom, (table, _, _) in zip(chroms, results):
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
    commands = next(logs for _, logs, reason in results if not reason)
    return track[COORDS + [f'E{i + 1}' for i in range(n_eigs)]], commands, not_computed

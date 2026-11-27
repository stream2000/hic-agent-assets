"""Reading a contact map that is not a cooler: Juicer's dense intra-chromosomal text matrices and the .hic.

A `matrix` object carries the fact matrix_format: absent (a cooler/mcool), `juicer_dense` (one registered text file per
chromosome, what CustardPy's makeMatrix_intra.sh writes: <label>/Matrix/intrachromosomal/<res>/observed.<NORM>.<chr>.matrix.gz,
first row and first column the bin starts, 0.0 for an empty bin) or `juicer_hic` (the sample's .hic). This module
gives the one dense file of a chromosome for the first two (the third is dumped in the image with CustardPy's own
two commands) and reads it. Operators that read only coolers call require_cooler."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DENSE = 'juicer_dense'
HIC = 'juicer_hic'


def format_of(obj):
    """cooler | juicer_dense | juicer_hic."""
    return obj.facts.get('matrix_format') or 'cooler'


def require_cooler(obj, operator, also=()):
    """Require a cooler or one of the Juicer formats named in `also`."""
    if format_of(obj) != 'cooler' and format_of(obj) not in also:
        raise ValueError(f"{operator} reads cooler/mcool matrices; the matrix of {obj.facts.get('sample')} is "
                         f"{format_of(obj)} (a Juicer map). Juicer dense matrices and .hic are supported by "
                         "insulation (method=custardpy_image), compartment_call (method=custardpy_juicer), and "
                         "reference_drf_custardpy, reference_drf and reference_drf_cosine. Register a cooler/mcool for other operators that require it.")


def chrom_sizes(obj):
    return {str(c): int(n) for c, n in obj.facts['reference']['chroms']}


def resolution(obj):
    return int(obj.facts['binning']['bin_size'])


def normalization_of(obj, wanted):
    """The normalization the map is read with: the registered one of a dense matrix (a different one asked for is an
    error, a Juicer dump is not renormalized), the one asked for of a .hic when the .hic has it."""
    fmt = format_of(obj)
    if fmt == DENSE:
        registered = obj.facts['matrix_normalization']
        if wanted and wanted != registered:
            raise ValueError(f"the Juicer dense matrices of {obj.facts['sample']} are {registered}-normalized and a dense "
                             f"matrix cannot be renormalized; normalization={wanted!r} was asked: give {registered!r}, or "
                             "register the dumps made with the other normalization")
        return registered
    if not wanted:
        raise ValueError(f"the .hic of {obj.facts['sample']} needs a normalization to dump with; it has {obj.facts['normalizations']}")
    if wanted not in obj.facts['normalizations']:
        raise ValueError(f"the .hic of {obj.facts['sample']} has no normalization {wanted}; registered: {obj.facts['normalizations']}")
    return wanted


def dense_file(obj, chrom):
    """The registered dense text file of a chromosome (juicer_dense only): the map's folder (obj.path) and the file name
    registered for the chromosome (the names, not the folder, are what the reuse key sees)."""
    names = obj.facts['dense_names']
    if chrom not in names:
        raise ValueError(f"the Juicer dense matrices of {obj.facts['sample']} have no {chrom}; registered: {list(names)}")
    return Path(obj.path) / names[chrom]


def read_dense(path):
    """The dense matrix as an array: the first row and first column are coordinates (CustardPy loadDenseMatrix)."""
    data = pd.read_csv(path, sep='\t', index_col=0)
    return data.to_numpy(dtype=float), data.index.to_numpy(dtype='int64')


def make_dense(ctx, obj, chrom, norm, base, *, fast_gzip=False, allow_empty=False):
    """The dense text matrix of one chromosome of a .hic, made with CustardPy's own two commands (makeMatrix_intra.sh
    :67 and :73) in the image; returns (path, the commands as run). Registered commands: dump, dense."""
    base.mkdir(parents=True, exist_ok=True)
    sizes = chrom_sizes(obj)
    genometable = base / 'genometable.txt'
    # convert_JuicerDump_to_dense.py reads the genome table with pandas, which makes a bare number (a .hic that names
    # its chromosomes 1, 2, ... X) an integer index it then cannot find the name in; the name is only used to look up
    # the length, so the dense step gets a 'chr' name for such a chromosome.
    dense_chrom = f'chr{chrom}' if chrom.isdigit() else chrom
    genometable.write_text(f'{dense_chrom}\t{sizes[chrom]}\n')
    fields = dict(hic=obj.path, normalization=norm, resolution=resolution(obj), chrom=chrom, dense_chrom=dense_chrom,
                  dump=base / 'dump.txt', matrix=base / 'observed.matrix.gz', genometable=genometable)
    commands = {}
    for name in ('dump', 'dense'):
        command_name, read = name, [obj.path]
        if name == 'dense' and fast_gzip:
            command_name = 'dense_fast'
            fields['gzip_wrapper'] = Path(__file__).with_name('juicer_dense_fast_gzip.py')
            read.append(fields['gzip_wrapper'])
        log, command = ctx.container.run(command_name, fields, read=read, log_name=f'{name}.{base.parent.name}.{chrom}')
        if 'java.lang.OutOfMemoryError' in log.read_text(errors='replace'):
            raise ctx.container.error(f'{name} of {chrom} ran out of Java heap (OutOfMemoryError in the log)', log)
        if name == 'dump' and (not fields['dump'].exists() or fields['dump'].stat().st_size == 0):
            if allow_empty:
                return None, {}
            raise ctx.container.error(f"juicer_tools dump of {chrom} is empty: the .hic of {obj.facts['sample']} has no "
                                      f'{norm}-normalized contacts there at {resolution(obj)} bp', log)
        commands[name] = command
    fields['dump'].unlink()
    return fields['matrix'], commands


class DenseMap:
    """A `juicer_dense` map, or a `.hic` dumped one chromosome at a time in the image (make_dense: CustardPy's own two
    commands, so the operator reads the same dense matrix CustardPy's scripts read), through the few calls the
    cooler-based operators make on a cooler: binsize, chromnames, bin_table(chrom) and cis(chrom, target). The matrix
    is Juicer's own normalization (registered for dense matrices, which cannot be renormalized; `normalization` of a
    .hic, which must hold it); empty and unmeasurable bins are 0.0 in the file, so there is no weight-based support
    mask. A .hic needs `ctx` (the image step and its scratch directory)."""

    def __init__(self, obj, ctx=None, normalization=None, *, fast_gzip=False):
        fmt = format_of(obj)
        if fmt == DENSE:
            self.normalization = obj.facts['matrix_normalization']
        elif fmt == HIC and ctx is not None:
            self.normalization = normalization_of(obj, normalization)
        else:
            raise ValueError(f"{obj.facts.get('sample')} is not a Juicer dense matrix"
                             + (' (a .hic is read with the operator context)' if fmt == HIC else ''))
        self.obj, self.ctx, self.format = obj, ctx, fmt
        self.fast_gzip = fast_gzip
        self.sizes = chrom_sizes(obj)
        self.chromnames = list(self.sizes)
        self.binsize = resolution(obj)
        self.commands, self._dumped = {}, {}

    def dense_path(self, chrom):
        """The dense text matrix of a chromosome: the registered file, or the .hic's dump (made once per chromosome)."""
        if self.format == DENSE:
            return dense_file(self.obj, chrom)
        if chrom not in self._dumped:
            if chrom not in self.sizes:
                raise ValueError(f"the .hic of {self.obj.facts.get('sample')} has no {chrom}; it has {self.chromnames}")
            base = self.ctx.tmp / 'dense' / str(self.obj.facts.get('sample')) / chrom
            options = {'fast_gzip': True} if self.fast_gzip else {}
            self._dumped[chrom], made = make_dense(self.ctx, self.obj, chrom, self.normalization, base, **options)
            self.commands.update(made)
        return self._dumped[chrom]

    def n_bins(self, chrom):
        return -(-self.sizes[chrom] // self.binsize)

    def bin_table(self, chrom):
        starts = np.arange(self.n_bins(chrom)) * self.binsize
        return pd.DataFrame({'chrom': chrom, 'start': starts, 'end': np.minimum(starts + self.binsize, self.sizes[chrom])})

    def cis(self, chrom, target):
        """(sparse symmetric matrix scaled so its total is `target`, all-True support mask, total before scaling): the sum
        is over the whole symmetric matrix including the diagonal, as CustardPy's JuicerMatrix RPM
        (raw * 10000000 / nansum(raw))."""
        path = self.dense_path(chrom)
        dense, starts = read_dense(path)
        n = self.n_bins(chrom)
        if dense.shape != (n, n) or starts[0] != 0 or starts[1] != self.binsize:
            raise ValueError(f"{path} is {dense.shape} with first bins {starts[:2].tolist()}, "
                             f"not the {n} x {n} matrix of {chrom} at {self.binsize} bp starting at 0")
        if np.any(np.isinf(dense)) or np.any(dense[np.isfinite(dense)] < 0):
            raise ValueError('DRF requires nonnegative finite contacts (NaN pixels are handled explicitly)')
        total = float(np.nansum(dense))
        if not total > 0:
            raise ValueError(f'{chrom} has no positive cis contact sum for RPM normalization')
        scaled = np.nan_to_num(dense, nan=0.0) * (target / total)
        return sparse.csr_matrix(scaled), np.ones(n, bool), total

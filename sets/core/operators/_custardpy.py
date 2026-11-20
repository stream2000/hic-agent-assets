"""Read CustardPy products while retaining their source and named columns."""
import json
from pathlib import Path

import pandas as pd

from hicagent.asset_api import sha256_file

from ._common import on_analysed


def toolchain():
    return json.loads((Path(__file__).parents[1] / 'references/custardpy.json').read_text())


def eigen_product(product, n_eigs):
    path = Path(product['path'])
    digest = sha256_file(path)  # Missing products fail even if a shell exited zero.
    if digest.removeprefix('sha256:') != product['sha256'].removeprefix('sha256:'):
        raise ValueError(f'CustardPy product differs from registered sha256: {path}')
    frame = pd.read_csv(path, sep='\t')
    columns = ['chrom', 'start', 'end', *[f'E{i+1}' for i in range(n_eigs)]]
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f'CustardPy eigenvector product lacks named columns {sorted(missing)}: {path}')
    provenance = dict(product, sha256=digest, reference_implementation=toolchain())
    # A current image hash cannot establish which image generated an old file.
    provenance.setdefault('producer_image_sha256', None)
    provenance.setdefault('command', 'unverified: historical command was not recorded')
    provenance.setdefault('parameters', 'unverified: historical parameters were not recorded')
    return frame[columns], provenance


def bedpe_product(path):
    """Juicer's named header, or the six-column headerless BEDPE contract."""
    with Path(path).open() as handle:
        first = handle.readline().rstrip('\r\n')
    columns = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
    if first.startswith('#'):
        aliases = {'chr1': 'chrom1', 'x1': 'start1', 'x2': 'end1',
                   'chr2': 'chrom2', 'y1': 'start2', 'y2': 'end2'}
        names = [aliases.get(name, name) for name in first.lstrip('#').split('\t')]
        missing = set(columns) - set(names)
        if missing:
            raise ValueError(f'CustardPy BEDPE lacks named columns {sorted(missing)}: {path}')
        # Juicer also writes a second '# juicer_tools version ...' line.
        # Resolve positions from the header names, then skip all comment lines.
        selected = {names.index(name): name for name in columns}
        frame = pd.read_csv(path, sep='\t', comment='#', header=None,
                            usecols=sorted(selected)).rename(columns=selected)
        return frame[columns]
    return pd.read_csv(path, sep='\t', header=None, usecols=range(6), names=columns)


def matrix_names(names, chroms):
    """Each chromosome name of a file as the matrix spells it ('chr' added or dropped when the file names it the
    other way); a name the matrix does not have stays as written."""
    chroms = [str(c) for c in chroms]
    out = {}
    for name in dict.fromkeys(map(str, names)):
        bare = name.removeprefix('chr')
        out[name] = next((c for c in (name, bare, 'chr' + bare) if c in chroms), name)
    return out


def registered_feature(obj, kind):
    """What the dataset registry records for a matrix's feature role (files.features.<kind>: path, sha256,
    algorithm), or None."""
    return (obj.facts.get('features') or {}).get(kind)


def registered_features(obj, kind, chroms=(), missing=None):
    """The one reader of a matrix's registered features (Juicer HiCCUPS loops, Arrowhead blocks): every verb that
    counts, matches or uses them reads them here, so they all see the same rows.

    The BEDPE is read as the lab pipeline writes it (bedpe_product); chromosome names follow the matrix; only
    intra-chromosomal rows on the analysed chromosomes are kept (chroms, or every chromosome of the matrix when
    chroms is empty); coordinates are int64. Returns (rows, the registry record, rows in the file). Raises
    ValueError(missing) when the sample has no such feature."""
    feature = registered_feature(obj, kind)
    if feature is None:
        raise ValueError(missing or f"{obj.facts.get('sample')}: no registered {kind} (files.features.{kind})")
    frame = bedpe_product(feature['path'])
    matrix_chroms = [str(c) for c, _ in (obj.facts.get('reference') or {}).get('chroms', [])]
    names = matrix_names(pd.concat([frame.chrom1, frame.chrom2]), matrix_chroms)
    frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str).apply(lambda c: c.map(names))
    wanted = [str(c) for c in chroms] or matrix_chroms
    # a file whose rows are all on chromosomes spelled otherwise would give no loops and no error (on_analysed)
    rows = on_analysed(frame.loc[frame.chrom1.eq(frame.chrom2)], wanted,
                       f"the registered {kind} calls of {obj.facts.get('sample')} ({feature['path']})", ('chrom1', 'chrom2'))
    rows = rows.astype({c: 'int64' for c in ('start1', 'end1', 'start2', 'end2')}).reset_index(drop=True)
    return rows, feature, int(len(frame))

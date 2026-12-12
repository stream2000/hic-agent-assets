"""Signal helpers: a 1D track (bigWig or bedGraph) averaged over given bins, interval classes of a track table, and a
compartment track read as A/B classes.

Bin value = the mean of the track over the bases of the bin the track covers (bases without an interval are left out;
a bin with none is NaN): pyBigWig stats(type='mean', exact=True) for a bigWig, the same covered-base mean computed
from the intervals for a bedGraph (its intervals must not overlap)."""
import gzip
import re

import numpy as np
import pandas as pd

from _hic import name_map


def _is_bigwig(path):
    with open(path, 'rb') as fh:
        magic = fh.read(4)
    return magic in (b'\x26\xfc\x8f\x88', b'\x88\x8f\xfc\x26')


def read_bedgraph(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as fh:
        for line in fh:
            if line.startswith(('#', 'track', 'browser')) or not line.strip():
                continue
            f = line.split()
            rows.append((f[0], int(f[1]), int(f[2]), float(f[3]) if f[3] not in ('NA', 'nan', 'NaN', '.') else np.nan))
    t = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'value'])
    return t[np.isfinite(t.value)]


def _covered(starts, ends, values, x):
    """(sum of value x covered bases, covered bases) of the intervals below each coordinate x; intervals sorted, disjoint."""
    widths = ends - starts
    cum_w = np.concatenate([[0.0], np.cumsum(widths * values)])
    cum_l = np.concatenate([[0], np.cumsum(widths)])
    j = np.searchsorted(starts, x, side='right') - 1
    jj = np.maximum(j, 0)
    part = np.clip(x - starts[jj], 0, widths[jj]) if len(starts) else np.zeros(len(x))
    w = np.where(j >= 0, cum_w[jj] + part * (values[jj] if len(starts) else 0), 0.0)
    l = np.where(j >= 0, cum_l[jj] + part, 0)
    return w, l


def bin_means(path, bins):
    """(values, covered_bp, facts) of the track on each row of `bins` (chrom, start, end), in order."""
    out = np.full(len(bins), np.nan)
    cov = np.zeros(len(bins), dtype=np.int64)
    chroms = bins.chrom.astype(str)
    if _is_bigwig(path):
        import pyBigWig
        bw = pyBigWig.open(str(path))
        mapping = name_map(chroms.unique(), list(bw.chroms()), join=('bins', 'bigWig'))
        for c, idx in bins.groupby(chroms).groups.items():
            if c not in mapping:
                continue
            name, size = mapping[c], bw.chroms()[mapping[c]]
            pos = bins.index.get_indexer(idx)
            bs = bins.start.to_numpy(np.int64)[pos]
            be = np.minimum(bins.end.to_numpy(np.int64)[pos], size)
            widths = be - bs
            width = int(pd.Series(widths).mode().iloc[0]) if len(widths) else 0
            # bins on a regular grid from 0 are read from one call per chromosome (pyBigWig splits [0, n*width) into n
            # equal bins); any other bin (the shorter last bin, an irregular table) is read alone
            aligned = (widths == width) & (bs % width == 0) if width else np.zeros(len(bs), bool)
            rest = np.flatnonzero(~aligned)
            if aligned.any():
                n = int(be[aligned].max() // width)
                mean = bw.stats(name, 0, n * width, type='mean', nBins=n, exact=True)
                frac = bw.stats(name, 0, n * width, type='coverage', nBins=n, exact=True)
                mean = np.array([np.nan if v is None else v for v in mean], dtype=float)
                frac = np.array([0.0 if f is None else f for f in frac], dtype=float)
                k = (bs[aligned] // width).astype(np.int64)
                out[pos[aligned]] = mean[k]
                cov[pos[aligned]] = np.rint(frac[k] * width).astype(np.int64)
            for k in rest:
                s, e = int(bs[k]), int(be[k])
                if s >= e:
                    continue
                v = bw.stats(name, s, e, type='mean', exact=True)[0]
                f = bw.stats(name, s, e, type='coverage', exact=True)[0]
                out[pos[k]] = np.nan if v is None else v
                cov[pos[k]] = int(round((f or 0) * (e - s)))
        bw.close()
        kind = 'bigWig'
    else:
        t = read_bedgraph(path)
        mapping = name_map(chroms.unique(), t.chrom.unique(), join=('bins', 'track'))
        for c, idx in bins.groupby(chroms).groups.items():
            if c not in mapping:
                continue
            part = t[t.chrom == mapping[c]].sort_values('start')
            s, e, v = part.start.to_numpy(np.int64), part.end.to_numpy(np.int64), part.value.to_numpy(float)
            if len(s) > 1 and (s[1:] < e[:-1]).any():
                raise ValueError(f'{path}: bedGraph intervals overlap on {mapping[c]}; a bedGraph has one value per base')
            pos = bins.index.get_indexer(idx)
            bs, be = bins.start.to_numpy(np.int64)[pos], bins.end.to_numpy(np.int64)[pos]
            w1, l1 = _covered(s, e, v, bs)
            w2, l2 = _covered(s, e, v, be)
            length = l2 - l1
            with np.errstate(invalid='ignore', divide='ignore'):
                out[pos] = np.where(length > 0, (w2 - w1) / length, np.nan)
            cov[pos] = length
        kind = 'bedGraph'
    missing = sorted(set(chroms.unique()) - set(mapping))
    return out, cov, {'format': kind, 'chromosomes_not_in_track': missing,
                      'bins_with_value': int(np.isfinite(out).sum()), 'bins': len(bins)}


def classes_of(track, column, mode):
    """Class label per row: sign = A (column > 0) / B (< 0) / None; labels = the column's value (blank = None)."""
    if mode == 'sign':
        v = pd.to_numeric(track[column], errors='coerce').to_numpy(float)
        return pd.Series(np.where(v > 0, 'A', np.where(v < 0, 'B', None)), index=track.index, dtype=object)
    if mode == 'labels':
        s = track[column].astype(object)
        return s.where(s.notna() & s.astype(str).ne('') & s.astype(str).ne('nan'))
    raise ValueError(f'classes is sign or labels, got {mode!r}')


MISSING = ('', 'nan', 'NaN', 'NA', 'N/A', 'None', '.')


def read_class_track(path, column):
    """chrom start end value of a compartment track: a headed table (value = column) or a headerless BED of labels
    (value = 4th field)."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as fh:
        head = fh.readline().rstrip('\n').split('\t')
    if 'chrom' in head and 'start' in head:
        t = pd.read_csv(path, sep='\t')
        if column not in t.columns:
            raise ValueError(f'track {path}: no column {column!r} (has {list(t.columns)}); set track_column')
        t = t[['chrom', 'start', 'end', column]].rename(columns={column: 'value'})
    else:
        t = pd.read_csv(path, sep='\t', header=None, comment='#', usecols=[0, 1, 2, 3],
                        names=['chrom', 'start', 'end', 'value'], keep_default_na=False)
    t['chrom'] = t.chrom.astype(str)
    t['start'] = t.start.astype(np.int64)
    t['end'] = t.end.astype(np.int64)
    return t


def ab_class(values):
    """+1 (A), -1 (B), 0 (no class) per row: numbers by sign (0 or missing: no class); labels by their last letter
    once trailing digits are removed ('A', 'Strong B', 'A1'), a missing mark (NA, NaN, '.') and any other label no
    class."""
    num = pd.to_numeric(values, errors='coerce')
    text = values.astype(str).str.strip()
    missing = text.isin(MISSING)
    if num.notna().any() and (num.notna() | missing).all():
        v = num.to_numpy(float)
        return np.where(v > 0, 1, np.where(v < 0, -1, 0)).astype(np.int8)
    out = []
    for x, m in zip(text, missing):
        tail = '' if m else re.sub(r'\d+$', '', x)[-1:].upper()
        out.append(1 if tail == 'A' else -1 if tail == 'B' else 0)
    return np.array(out, dtype=np.int8)

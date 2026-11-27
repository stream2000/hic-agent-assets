"""distal_local_ratio: HOMER's compaction scores per bin, DLR (distal-to-local log2 ratio) and ICF (inter-chromosomal
fraction), from one map's raw contacts (Heinz et al. 2018; HOMER analyzeHiC -compactionStats, SeqTag.cpp).

Per bin i, over its row of contacts at `resolution` (each contact counted at both of its ends, so a contact of bin i
with itself counts twice, as HOMER counts read ends):
  self   = partners at |start_j - start_i| < self_distance (HOMER HIC_DLR_DEFAULT_MINDISTANCE 1000: the bin itself
           at bins of 1 kb and more)
  local  = cis partners at self_distance <= distance < dlr_distance (HOMER "cohesin" interactions)
  distal = cis partners at distance >= dlr_distance
  trans  = partners on another chosen chromosome
  coverage = self + local + distal + trans
  dlr = log2((distal + 1) / (local + 1)); icf = trans / coverage. A bin with no contact has no value (HOMER writes 0).
Distances are between bin starts, as HOMER measures them. With a weight, each pixel is count x w_i x w_j and bins
without a weight have no value.

Inputs: map. Params: resolution, chroms, weight, dlr_distance, self_distance, pseudocount, center.
"""
import cooler
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, write_result

CHUNK = 5_000_000


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    if not chroms:
        raise ValueError(f"chroms {p['chroms']!r} selects no chromosome of the map ({list(clr.chromnames)[:12]}); give a list")
    dlr_distance, self_distance = int(p['dlr_distance']), int(p['self_distance'])
    if not 0 < self_distance < dlr_distance:
        raise ValueError(f'self_distance ({self_distance}) must be positive and below dlr_distance ({dlr_distance})')
    pseudo = float(p['pseudocount'])
    bins = clr.bins()[:]
    chrom_code = pd.Categorical(bins.chrom, categories=list(clr.chromnames)).codes.astype(np.int64)
    keep = bins.chrom.isin(chroms).to_numpy()
    start = bins.start.to_numpy(np.int64)
    weight = str(p['weight'])
    if weight.upper() == 'NONE':
        w = None
    else:
        if weight not in bins.columns:
            raise ValueError(f'the map has no weight column {weight!r} (columns {list(bins.columns)}); weight=NONE reads '
                             'raw counts (HOMER counts reads)')
        w = bins[weight].to_numpy(float)
    n = len(bins)
    sums = {k: np.zeros(n) for k in ('self', 'local', 'distal', 'trans')}
    n_pixels = clr.info['nnz']
    for lo in range(0, n_pixels, CHUNK):
        px = clr.pixels()[lo:min(lo + CHUNK, n_pixels)]
        b1, b2 = px.bin1_id.to_numpy(np.int64), px.bin2_id.to_numpy(np.int64)
        v = px['count'].to_numpy(float)
        ok = keep[b1] & keep[b2]
        if w is not None:
            v = v * w[b1] * w[b2]
            ok &= np.isfinite(v)
        b1, b2, v = b1[ok], b2[ok], v[ok]
        cis = chrom_code[b1] == chrom_code[b2]
        dist = np.abs(start[b2] - start[b1])
        cls = np.where(~cis, 'trans', np.where(dist < self_distance, 'self',
                                               np.where(dist < dlr_distance, 'local', 'distal')))
        for name in sums:
            m = cls == name
            # each contact counts at both ends; a contact of a bin with itself counts twice in that bin
            sums[name] += np.bincount(b1[m], weights=v[m], minlength=n) + np.bincount(b2[m], weights=v[m], minlength=n)
    frame = bins.loc[keep, ['chrom', 'start', 'end']].reset_index(drop=True)
    for name in ('self', 'local', 'distal', 'trans'):
        frame[name] = sums[name][keep]
    frame['coverage'] = frame[['self', 'local', 'distal', 'trans']].sum(axis=1)
    empty = frame.coverage.le(0).to_numpy()
    if w is not None:
        empty |= ~np.isfinite(w[keep])
    frame['dlr'] = np.where(empty, np.nan, np.log2((frame.distal + pseudo) / (frame.local + pseudo)))
    with np.errstate(invalid='ignore', divide='ignore'):
        frame['icf'] = np.where(empty, np.nan, frame.trans / frame.coverage)
    median = float(np.nanmedian(frame.dlr)) if np.isfinite(frame.dlr).any() else np.nan
    if p['center'] == 'genome_median':
        frame['dlr_uncentred'] = frame.dlr
        frame['dlr'] = frame.dlr - median
    elif p['center'] != 'none':
        raise ValueError(f"center is 'none' or 'genome_median', got {p['center']!r}")
    frame = frame[['chrom', 'start', 'end', 'dlr', 'icf', 'coverage', 'self', 'local', 'distal', 'trans']
                  + (['dlr_uncentred'] if 'dlr_uncentred' in frame else [])]
    total = float(frame.coverage.sum())
    summary = pd.DataFrame([dict(median_dlr=median, pooled_icf=float(frame.trans.sum()) / total if total else np.nan,
                                 median_icf=float(np.nanmedian(frame.icf)) if np.isfinite(frame.icf).any() else np.nan,
                                 n_bins=len(frame), n_bins_with_contacts=int((~empty).sum()), bin_size=int(clr.binsize),
                                 dlr_distance=dlr_distance, center=p['center'])])
    tables = {}
    for name, table in [('bins', frame), ('summary', summary)]:
        path = out / f'{name}.tsv'
        table.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes = []
    if empty.any():
        notes.append(f'{int(empty.sum())} of {len(frame)} bins have no contact{"" if w is None else " or no weight"} '
                     'and no DLR or ICF (HOMER writes 0 for them)')
    if len(chroms) < 2:
        notes.append('one chromosome chosen: every bin\'s ICF is 0 (no other chromosome to contact)')
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, weight=weight, dlr_distance=dlr_distance,
                 self_distance=self_distance, pseudocount=pseudo, center=p['center'], seconds=timer.seconds(),
                 tool='HOMER analyzeHiC -compactionStats definitions (SeqTag.cpp), numpy bincount over cooler pixels')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

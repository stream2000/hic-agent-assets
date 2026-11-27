"""region_contact_counts: raw Hi-C contacts inside a region, and from it to the rest of its chromosome and to other
chromosomes (Chandra et al. 2015, a TAD as a probe).

Inputs: map (cooler URI; raw counts); region_set (optional): a BED file whose intervals are counted beside `regions`.
Params: regions (list of 'chrom:start-end' or [chrom, start, end]), membership, region_windows (midpoint = as given;
plus1 / minus1 = edges moved one bin out / in), summary_region.

Each raw contact is counted once from the stored pixels (the diagonal included): internal = both ends in the region,
external cis = one end in it and one elsewhere on its chromosome, external trans = one end on another chromosome.
Rates are per million of all map contacts; internal_over_external = internal / (external cis + external trans).

Beside them, from the same pass:
- internal splits into internal_diagonal (both ends less than off_diagonal_from bins apart: by default the same bin)
  and internal_off_diagonal (contacts between different positions of the region);
- the map's cis and trans totals, so each count is also given over the denominator of its own kind
  (internal and external cis per million cis contacts, external trans per million trans contacts) and cis_share says
  how much of the map is cis. A change in the map's trans share moves every per-million-of-all rate together; the
  same-kind rates do not move with it.
Outputs: counts.tsv (every region and window) and summary.tsv (one row: summary_region at the regions as given)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _oci import PIXEL_CHUNK, SHIFTS, VALUES, parse_region, region_bins

SPLIT = ['internal_diagonal', 'internal_off_diagonal']
KIND = ['internal_off_diagonal_per_million_cis', 'internal_per_million_cis', 'external_cis_per_million_cis',
        'external_trans_per_million_trans']
EXTRA = SPLIT + ['internal_off_diagonal_per_million', 'total_cis', 'total_trans', 'cis_share', *KIND,
                 'internal_off_diagonal_over_external']


def split_counts(clr, regions, membership, shift, off_from):
    """[(key, row)]: the old region counts (internal, external cis, external trans, total, per million of total,
    internal / external; _oci.region_counts, numerics unchanged) and, from the same pass over the stored pixels, the
    diagonal / off-diagonal split of internal and the map's cis and trans totals with the same-kind rates."""
    bins = clr.bins()[['start', 'end']][:]
    selected = region_bins(clr, bins, regions, membership, shift)
    offsets = np.asarray(clr._load_dset('indexes/chrom_offset'))
    sums = {key: [0, 0, 0, 0, 0] for key in selected}          # internal, cis, trans, internal_diagonal, internal_off
    total = cis_total = 0
    with clr.open('r') as group:
        pixels = group['pixels']
        size = len(pixels['count'])
        for start in range(0, size, PIXEL_CHUNK):
            chunk = slice(start, start + PIXEL_CHUNK)
            first = pixels['bin1_id'][chunk]
            second = pixels['bin2_id'][chunk]
            count = pixels['count'][chunk]
            if clr.storage_mode == 'square':
                upper = first <= second
                first, second, count = first[upper], second[upper], count[upper]
            total += count.sum().item()
            same_chrom = np.searchsorted(offsets, first, side='right') == np.searchsorted(offsets, second, side='right')
            cis_total += count[same_chrom].sum().item()
            near = (second - first) < off_from
            for key, (_, _, _, lo, hi, indexes, _, _) in selected.items():
                if not len(indexes):
                    continue
                left, right = indexes[0], indexes[-1]
                inside1 = (left <= first) & (first <= right)
                inside2 = (left <= second) & (second <= right)
                internal = inside1 & inside2
                external = inside1 ^ inside2
                cis = (lo <= first) & (first < hi) & (lo <= second) & (second < hi)
                for i, mask in enumerate((internal, external & cis, external & ~cis, internal & near, internal & ~near)):
                    sums[key][i] += count[mask].sum().item()
    trans_total = total - cis_total
    out = []
    for key, values in sums.items():
        internal, cis, trans, diagonal, off = values
        name, s, e, _, _, indexes, used_s, used_e = selected[key]
        row = dict(chrom=name, start=s, end=e, used_start=used_s, used_end=used_e, n_bins=int(len(indexes)))
        if shift and not len(indexes):          # a shifted window with no bin left reads as missing (old rule)
            row.update({v: np.nan for v in VALUES + EXTRA})
            out.append((key, row))
            continue

        def per(value, denominator):
            return value * 1_000_000 / denominator if denominator else np.nan
        rates = [per(v, total) for v in (internal, cis, trans)]
        ratio = internal / (cis + trans) if cis + trans else np.nan
        row.update(dict(zip(VALUES, (internal, cis, trans, total, *rates, ratio))))
        row.update(internal_diagonal=diagonal, internal_off_diagonal=off,
                   internal_off_diagonal_per_million=per(off, total), total_cis=cis_total, total_trans=trans_total,
                   cis_share=cis_total / total if total else np.nan,
                   internal_off_diagonal_per_million_cis=per(off, cis_total),
                   internal_per_million_cis=per(internal, cis_total), external_cis_per_million_cis=per(cis, cis_total),
                   external_trans_per_million_trans=per(trans, trans_total),
                   internal_off_diagonal_over_external=off / (cis + trans) if cis + trans else np.nan)
        out.append((key, row))
    return out


def bed_regions(path):
    out = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            f = line.split('\t') if '\t' in line else line.split()
            try:
                out.append([f[0], int(f[1]), int(f[2])])
            except (ValueError, IndexError):
                continue
    return out


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    given = list(p.get('regions') or [])
    if job['inputs'].get('region_set'):
        given += bed_regions(job['inputs']['region_set'])
    if not given:
        raise ValueError('give at least one region: regions=["chr18:58700000-67700000"] or a region_set BED file')
    regions = {}
    for text in given:
        name, chrom, start, end = parse_region(text, clr)
        regions.setdefault(f'{name}:{start}-{end}', (name, chrom, start, end))
    windows = list(dict.fromkeys(p.get('region_windows') or ['midpoint']))
    unknown = [w for w in windows if w not in SHIFTS]
    if unknown:
        raise ValueError(f'region_windows names {unknown}; choose from {sorted(SHIFTS)}')
    off_from = int(p['off_diagonal_from'])
    if off_from < 1:
        raise ValueError('off_diagonal_from is at least 1 (1 = only same-bin contacts are the diagonal)')
    rows = []
    for window in windows:
        for key, row in split_counts(clr, regions, p['membership'], SHIFTS[window], off_from):
            rows.append(dict(region=key, region_window=window, edge_shift_bins=SHIFTS[window], bin_size=int(clr.binsize),
                             membership=p['membership'], **row))
    counts = pd.DataFrame(rows)
    counts.to_csv(out / 'counts.tsv', sep='\t', index=False)
    first = next(iter(regions))
    wanted = p.get('summary_region')
    if wanted is not None:
        name, _, start, end = parse_region(wanted, clr)
        first = f'{name}:{start}-{end}'
        if first not in regions:
            raise ValueError(f'summary_region {wanted!r} is not one of the regions counted ({list(regions)})')
    head = counts.loc[(counts.region == first) & (counts.region_window == 'midpoint')] if 'midpoint' in windows else \
        counts.loc[counts.region == first].head(1)
    head[['region', 'region_window', *VALUES, *EXTRA, 'n_bins']].to_csv(out / 'summary.tsv', sep='\t', index=False)
    facts = {'n_regions': len(regions), 'region_windows': windows, 'membership': p['membership'],
             'off_diagonal_from_bins': off_from, 'cis_share_of_map': float(head['cis_share'].iloc[0]) if len(head) else None,
             'bin_size': int(clr.binsize), 'summary_region': first,
             'regions_without_bins': sorted(set(counts.loc[counts.n_bins == 0, 'region'])), 'seconds': timer.seconds()}
    notes = []
    if len(regions) > 1:
        notes.append(f'{len(regions)} regions are in counts.tsv; the per-sample summary (for compare) is {first}; '
                     'give summary_region to read another')
    if facts['regions_without_bins']:
        notes.append(f'regions with no bin under the membership rule (missing counts): {facts["regions_without_bins"]}')
    write_result(job, tables={'counts': out / 'counts.tsv', 'summary': out / 'summary.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

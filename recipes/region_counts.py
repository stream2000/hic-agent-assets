"""region_contact_counts: raw Hi-C contacts inside a region, and from it to the rest of its chromosome and to other
chromosomes (Chandra et al. 2015, a TAD as a probe).

Inputs: map (cooler URI; raw counts); region_set (optional): a BED file whose intervals are counted beside `regions`.
Optional classes: named BEDs whose union of covered bins is read as one region per name.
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
  same-kind rates do not move with it;
- the same counts against this map's own distance decay: the expected of a pixel at separation d is the chromosome's
  raw contacts at d over its pixels at d (cooltools expected_cis with clr_weight_name=None, ignore_diags=0, unsmoothed:
  count.sum / n_valid), summed over the region's off-diagonal pixels (internal_off_diagonal_oe) and over its pixels to
  the rest of the chromosome (external_cis_oe); and both counts per distance band of separation (by_distance.tsv: raw
  contacts, expected, O/E, per million cis contacts).
trans_by_region.tsv reads trans endpoint shares and coverage of each region or class.
Outputs: counts.tsv (every region and window), by_distance.tsv (every region, window, kind and band) and summary.tsv
(one row: summary_region at the regions as given)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, raw_cis_trans, read_job, write_result
from _oci import PIXEL_CHUNK, SHIFTS, VALUES, parse_region, region_bins
from _qc import LONG_RANGE_BP

SPLIT = ['internal_diagonal', 'internal_off_diagonal']
KIND = ['internal_off_diagonal_per_million_cis', 'internal_per_million_cis', 'external_cis_per_million_cis',
        'external_trans_per_million_trans']
EXTRA = SPLIT + ['internal_off_diagonal_per_million', 'total_cis', 'total_trans', 'cis_share', *KIND,
                 'internal_off_diagonal_over_external', 'internal_off_diagonal_oe', 'external_cis_oe']
KINDS = ('internal_off_diagonal', 'external_cis')


def pairs_at_distance(n_chrom_lo, n_chrom_hi, left, right, off_from):
    """(internal, external): per separation d (bins, 0 .. chromosome length - 1) the number of pixels i < j = i + d with
    both ends in [left, right] and d >= off_from, and with exactly one end in it and both on the chromosome
    [n_chrom_lo, n_chrom_hi)."""
    n = n_chrom_hi - n_chrom_lo
    d = np.arange(n)
    internal = np.clip(right - left + 1 - d, 0, None)
    internal[d < off_from] = 0
    up = np.clip(np.minimum(left - 1, right - d) - np.maximum(n_chrom_lo, left - d) + 1, 0, None)
    down = np.clip(np.minimum(right, n_chrom_hi - 1 - d) - np.maximum(left, right + 1 - d) + 1, 0, None)
    external = up + down
    external[0] = 0
    return internal, external


def band_label(lo, hi):
    def bp(x):
        return f'{x / 1e6:g}Mb' if x >= 1_000_000 or x == 0 else f'{x / 1e3:g}kb'
    return f'>={bp(lo)}' if hi == -1 else f'{bp(lo)}-{bp(hi)}'


def split_counts(clr, regions, membership, shift, off_from, bands=()):
    """[(key, row)]: the region counts (internal, external cis, external trans, total, per million of total,
    internal / external; _oci.region_counts, numerics unchanged) and, from the same pass over the stored pixels, the
    diagonal / off-diagonal split of internal and the map's cis and trans totals with the same-kind rates."""
    bins = clr.bins()[['start', 'end']][:]
    selected = region_bins(clr, bins, regions, membership, shift)
    offsets = np.asarray(clr._load_dset('indexes/chrom_offset'))
    sums = {key: [0, 0, 0, 0, 0] for key in selected}          # internal, cis, trans, internal_diagonal, internal_off
    total = cis_total = 0
    chrom_of = {}                                               # chromosome (lo, hi) of each region with bins
    for key, (_, _, _, lo, hi, indexes, _, _) in selected.items():
        if len(indexes):
            chrom_of[key] = (lo, hi)
    by_diag = {ext: np.zeros(ext[1] - ext[0]) for ext in set(chrom_of.values())}   # raw cis contacts per separation
    obs = {key: {k: np.zeros(hi - lo) for k in KINDS} for key, (lo, hi) in chrom_of.items()}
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
            sep = second - first
            near = sep < off_from
            for (lo, hi), hist in by_diag.items():
                on = same_chrom & (lo <= first) & (first < hi)
                if on.any():
                    hist += np.bincount(sep[on], weights=count[on], minlength=len(hist))[:len(hist)]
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
                size_c = hi - lo
                for kind, mask in (('internal_off_diagonal', internal & ~near), ('external_cis', external & cis)):
                    if mask.any():
                        obs[key][kind] += np.bincount(sep[mask], weights=count[mask], minlength=size_c)[:size_c]
    trans_total = total - cis_total
    out, banded = [], []
    for key, values in sums.items():
        internal, cis, trans, diagonal, off = values
        name, s, e, _, _, indexes, used_s, used_e = selected[key]
        row = dict(chrom=name, start=s, end=e, used_start=used_s, used_end=used_e, n_bins=int(len(indexes)))
        if not len(indexes):                    # a window with no bin reads as missing
            if shift:
                row.update({v: np.nan for v in VALUES + EXTRA})
                out.append((key, row))
                continue
        oe = {}
        if len(indexes):
            lo, hi = chrom_of[key]
            n_c = hi - lo
            seps = np.arange(n_c)
            expected_pixel = by_diag[(lo, hi)] / (n_c - seps)          # count.sum / n_valid (every bin valid, raw)
            pairs = dict(zip(KINDS, pairs_at_distance(lo, hi, indexes[0], indexes[-1], off_from)))
            for kind in KINDS:
                exp_d = expected_pixel * pairs[kind]
                o, e = obs[key][kind].sum(), exp_d.sum()
                oe[kind] = o / e if e else np.nan
                for b_lo, b_hi in bands:
                    sel = (seps * clr.binsize >= b_lo) & ((seps * clr.binsize < b_hi) if b_hi != -1 else True)
                    if not pairs[kind][sel].any():
                        continue                # no pixel of this kind at these separations
                    o, e = obs[key][kind][sel].sum(), exp_d[sel].sum()
                    banded.append((key, dict(kind=kind, band=band_label(b_lo, b_hi),
                                             low_bp=int(b_lo), high_bp=int(b_hi), contacts=int(round(o)), expected=e,
                                             oe=o / e if e else np.nan,
                                             per_million_cis=o * 1_000_000 / cis_total if cis_total else np.nan)))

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
                   internal_off_diagonal_over_external=off / (cis + trans) if cis + trans else np.nan,
                   internal_off_diagonal_oe=oe.get('internal_off_diagonal', np.nan),
                   external_cis_oe=oe.get('external_cis', np.nan))
        out.append((key, row))
    return out, banded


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


def parsed_regions(given, clr):
    regions = {}
    for text in given:
        name, chrom, start, end = parse_region(text, clr)
        regions.setdefault(f'{name}:{start}-{end}', (name, chrom, start, end))
    return regions


def endpoint_readings(clr, regions, classes, membership, windows):
    bins = clr.bins()[['start', 'end']][:]
    lengths = (bins.end - bins.start).to_numpy()
    cis, trans, long_cis = raw_cis_trans(clr, clr.chromnames, by_bin=True)
    ends = cis + trans
    map_coverage = ends.sum() * 1_000_000 / lengths.sum()
    readings = []
    for window in windows:
        shift = SHIFTS[window]
        selected = region_bins(clr, bins, regions, membership, shift)
        groups = [(name, 'interval', row[5]) for name, row in selected.items()]
        for name, intervals in classes.items():
            parts = region_bins(clr, bins, intervals, membership, shift)
            indexes = np.unique(np.concatenate([row[5] for row in parts.values()])) if parts else np.array([], dtype=int)
            groups.append((name, 'class', indexes))
        for name, kind, indexes in groups:
            width = lengths[indexes].sum()
            all_ends, trans_ends, long_ends = ends[indexes].sum(), trans[indexes].sum(), long_cis[indexes].sum()
            readings.append(dict(region=name, region_kind=kind, region_window=window, n_bins=len(indexes), bin_bp=width,
                                 contact_ends=all_ends, trans_ends=trans_ends, long_cis_ends=long_ends,
                                 trans_fraction=trans_ends / all_ends if all_ends else np.nan,
                                 trans_over_long_cis=trans_ends / long_ends if long_ends else np.nan,
                                 trans_per_mb=trans_ends * 1_000_000 / width if width else np.nan,
                                 coverage_per_mb=all_ends * 1_000_000 / width if width else np.nan,
                                 map_coverage_per_mb=map_coverage))
    return pd.DataFrame(readings), map_coverage


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    given = list(p.get('regions') or [])
    if job['inputs'].get('region_set'):
        given += bed_regions(job['inputs']['region_set'])
    named = job['inputs'].get('classes') or {}
    if not isinstance(named, dict):
        raise ValueError('classes takes named files {class name: BED}')
    if not given and not named:
        raise ValueError('give regions=["chr18:58700000-67700000"], region_set or classes={class name: BED}')
    regions = parsed_regions(given, clr)
    classes = {name: parsed_regions(bed_regions(path), clr) for name, path in named.items()}
    windows = list(dict.fromkeys(p.get('region_windows') or ['midpoint']))
    unknown = [w for w in windows if w not in SHIFTS]
    if unknown:
        raise ValueError(f'region_windows names {unknown}; choose from {sorted(SHIFTS)}')
    off_from = int(p['off_diagonal_from'])
    if off_from < 1:
        raise ValueError('off_diagonal_from is at least 1 (1 = only same-bin contacts are the diagonal)')
    bands = [tuple(int(x) for x in b) for b in (p.get('distance_bands') or [])]
    for lo, hi in bands:
        if lo < 0 or (hi != -1 and hi <= lo):
            raise ValueError(f'distance_bands has [{lo}, {hi}]: each band is [lo, hi] in bp with hi > lo (hi -1 = no limit)')
    rows, band_rows = [], []
    for window in windows if regions else []:
        counted, banded = split_counts(clr, regions, p['membership'], SHIFTS[window], off_from, bands)
        for key, row in counted:
            rows.append(dict(region=key, region_window=window, edge_shift_bins=SHIFTS[window], bin_size=int(clr.binsize),
                             membership=p['membership'], **row))
        for key, row in banded:
            band_rows.append(dict(region=key, region_window=window, **row))
    summary_columns = ['region', 'region_window', *VALUES, *EXTRA, 'n_bins']
    counts = pd.DataFrame(rows) if rows else pd.DataFrame(columns=summary_columns)
    counts.to_csv(out / 'counts.tsv', sep='\t', index=False)
    by_distance = pd.DataFrame(band_rows, columns=['region', 'region_window', 'kind', 'band', 'low_bp', 'high_bp',
                                                   'contacts', 'expected', 'oe', 'per_million_cis'])
    by_distance.to_csv(out / 'by_distance.tsv', sep='\t', index=False)
    first = next(iter(regions), None)
    wanted = p.get('summary_region')
    if wanted is not None:
        name, _, start, end = parse_region(wanted, clr)
        first = f'{name}:{start}-{end}'
        if first not in regions:
            raise ValueError(f'summary_region {wanted!r} is not one of the regions counted ({list(regions)})')
    head = counts.loc[(counts.region == first) & (counts.region_window == 'midpoint')] if 'midpoint' in windows else \
        counts.loc[counts.region == first].head(1)
    head[summary_columns].to_csv(out / 'summary.tsv', sep='\t', index=False)
    endpoint, map_coverage = endpoint_readings(clr, regions, classes, p['membership'], windows)
    endpoint.to_csv(out / 'trans_by_region.tsv', sep='\t', index=False)
    facts = {'n_regions': len(regions), 'region_windows': windows, 'membership': p['membership'],
             'off_diagonal_from_bins': off_from, 'cis_share_of_map': float(head['cis_share'].iloc[0]) if len(head) else None,
             'bin_size': int(clr.binsize), 'summary_region': first, 'distance_bands': [list(b) for b in bands],
             'regions_without_bins': sorted(set(counts.loc[counts.n_bins == 0, 'region'])), 'seconds': timer.seconds()}
    facts['n_classes'] = len(classes)
    facts['map_coverage_per_mb'] = map_coverage
    facts['on_these_data'] = [f'Whole-map mean coverage is {map_coverage:,.4g} contact ends per Mb across all bins. '
                             'trans_by_region.tsv gives each region or class coverage over its selected bin spans. '
                             'For the coverage of a class across the assembly, give its full-assembly BED to classes.']
    bin_bp = int(clr.binsize)
    if LONG_RANGE_BP % bin_bp:
        cutoff = ((LONG_RANGE_BP + bin_bp - 1) // bin_bp) * bin_bp
        facts['on_these_data'].append(f'On the {bin_bp:,} bp grid, the long cis reading starts at {cutoff:,} bp '
                                     'between bin starts, the first represented distance at or above 20 kb.')
    notes = []
    if len(regions) > 1:
        notes.append(f'{len(regions)} regions are in counts.tsv; the per-sample summary (for compare) is {first}; '
                     'give summary_region to read another')
    if facts['regions_without_bins']:
        notes.append(f'regions with no bin under the membership rule (missing counts): {facts["regions_without_bins"]}')
    write_result(job, tables={'counts': out / 'counts.tsv', 'by_distance': out / 'by_distance.tsv',
                              'summary': out / 'summary.tsv', 'trans_by_region': out / 'trans_by_region.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()

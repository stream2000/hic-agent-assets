"""decay_ratio: one map's raw contact probability per log distance bin and its share of cis contacts per distance band,
the per-sample values a P(s) ratio between conditions is read from (the ratio itself is made by hicrun.compare).

The combined log bins pool raw cis contacts within the weight mask and divide by the sample's masked
cis total and the number of valid pixels. Band shares include the main diagonal in the cis total.
Distance quantiles start one bin apart and interpolate between diagonals. Parts reuse the same masked
raw counts. Balanced shares are kept in the output tables.
"""
import cooler
import cooltools
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, split_parts, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    lo, hi = D.check_ranges([p['ratio_range']], 'ratio_range')[0]
    bands = D.check_ranges(p['slope_ranges'], 'slope_ranges')
    density = int(p['bins_per_decade'])
    weight = None if str(p['weight']).upper() == 'NONE' else p['weight']
    raw = D.raw_expected(clr, D.chrom_view(clr, chroms), weight, int(job.get('nproc', 1)))
    bins, chroms_bins, without = D.logbin_probability(raw, density, lo, hi)
    shares, chroms_shares = D.band_fractions(raw, bands)
    if weight is None:
        shares['balanced_fraction'] = np.nan
        chroms_shares['balanced_fraction'] = np.nan
    else:
        balanced, chroms_balanced = D.balanced_band_fractions(raw, bands)
        shares['balanced_fraction'] = balanced.fraction.to_numpy()
        chroms_shares['balanced_fraction'] = chroms_balanced.fraction.to_numpy()
    qs = (0.25, 0.5, 0.75)
    whole, per_chrom = D.distance_quantiles(raw, qs)
    name_of = {q: f'distance_q{round(q * 100)}' for q in qs}
    chroms_quantiles = pd.DataFrame([{'chrom': r['chrom'], **{name_of[q]: r[q] for q in qs}} for r in per_chrom])
    summary = {'n_bins': len(bins), 'quantiles_from_bp': int(clr.binsize)}
    for i, row in shares.iterrows():
        summary[f'share_{i + 1}'] = row.fraction
        summary[f'balanced_share_{i + 1}'] = row.balanced_fraction
        summary[f'band_{i + 1}'] = f'{row.low_bp:.0f}-{row.high_bp:.0f}'
    summary.update({name_of[q]: whole[q] for q in qs})
    tables = {}
    frames = [('bins', bins), ('chroms_bins', chroms_bins), ('shares', shares),
              ('chroms_shares', chroms_shares), ('chroms_quantiles', chroms_quantiles),
              ('summary', pd.DataFrame([summary]))]
    parts = split_parts(chroms, map_names=clr.chromnames)
    if parts:
        coverage, rows = {}, []
        for name, members in parts.items():
            part = raw.loc[raw.region1.isin(members)]
            coverage[name] = D.cis_per_mb(part, clr.chromsizes[members])
            fractions, _ = D.band_fractions(part, bands)
            quantiles, _ = D.distance_quantiles(part, qs)
            row = dict(part=name, chroms=','.join(members), quantiles_from_bp=int(clr.binsize))
            row.update({f'share_{i}': v for i, v in enumerate(fractions.fraction, start=1)})
            row.update({name_of[q]: quantiles[q] for q in qs})
            rows.append(row)
        reference = coverage.get('autosomes', 0)
        for row in rows:
            row['cis_per_mb_all_diags_vs_autosomes'] = coverage[row['part']] / reference if reference > 0 else np.nan
        frames.append(('parts', pd.DataFrame(rows)))
    for name, frame in frames:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes = []
    if without:
        notes.append(f'{", ".join(without)}: zero cis contacts in the counting mask, so the per-chromosome P(s) is empty')
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, weight=p['weight'], bins_per_decade=density,
                 ratio_range=[lo, hi], bands=[list(b) for b in bands],
                 cis_contacts_raw=float(raw['count.sum'].sum()), chroms_without_valid_contacts=without,
                 seconds=timer.seconds(),
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chrom, ignore_diags 0, smooth off); '
                      'pooled raw count.sum / selected cis total / n_valid per log bin')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

"""decay_ratio: one map's raw contact probability per log distance bin and its share of cis contacts per distance band,
the per-sample values a P(s) ratio between conditions is read from (the ratio itself is made by hicrun.compare).

Inputs: map. Params: resolution, chroms, weight, bins_per_decade, ratio_range, slope_ranges (see measures/decay_ratio.yaml).

raw = cooltools expected_cis (view chrom, ignore_diags 0, smooth off, clr_weight_name weight): count.sum per diagonal with
the pixels of bins without a weight left out, and n_total (the possible pixels). Per chromosome, the raw contacts at the
diagonals of log bin floor(bins_per_decade log10 s) over the chromosome's raw cis total and over the bin's pixels, then
the equal-weight mean over chromosomes, for the bins whose geometric mid-distance lies in ratio_range. Band share = raw
contacts at distances in [lo, hi] (ends included) over the raw cis total (main diagonal included), chromosomes summed.
Core set contact_decay.decay_logbins, decay_bin_values and decay_band_fraction, logic unchanged.

Outputs: bins.tsv, chroms_bins.tsv, shares.tsv, chroms_shares.tsv, summary.tsv (one row: share_1, share_2, ... of the
slope_ranges bands and the number of P(s) bins)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    lo, hi = D.check_ranges([p['ratio_range']], 'ratio_range')[0]
    bands = D.check_ranges(p['slope_ranges'], 'slope_ranges')
    density = int(p['bins_per_decade'])
    raw = D.raw_expected(clr, D.chrom_view(clr, chroms), p['weight'], int(job.get('nproc', 1)))
    bins, chroms_bins, without = D.logbin_probability(raw, density, lo, hi)
    shares, chroms_shares = D.band_fractions(raw, bands)
    summary = {'n_bins': len(bins)}
    for i, row in shares.iterrows():
        summary[f'share_{i + 1}'] = row.fraction
        summary[f'band_{i + 1}'] = f'{row.low_bp:.0f}-{row.high_bp:.0f}'
    tables = {}
    for name, frame in [('bins', bins), ('chroms_bins', chroms_bins), ('shares', shares),
                        ('chroms_shares', chroms_shares), ('summary', pd.DataFrame([summary]))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes = []
    if without:
        notes.append(f'{", ".join(without)}: no cis contact between bins with a weight (every bin masked by the '
                     'balancing), so no P(s); left out of the mean over chromosomes')
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, weight=p['weight'], bins_per_decade=density,
                 ratio_range=[lo, hi], bands=[list(b) for b in bands],
                 cis_contacts_raw=float(raw['count.sum'].sum()), chroms_without_valid_contacts=without,
                 seconds=timer.seconds(),
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chrom, ignore_diags 0, smooth off); '
                      'raw count.sum / raw cis total / n_total per log bin, chromosomes averaged with equal weight')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

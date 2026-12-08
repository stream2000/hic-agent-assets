"""Raw stored cis/trans shares and the cis distance curve against each chromosome's pooled trans level.

Map shares count each stored upper-triangle pixel once, including the main diagonal. Per-chromosome shares count
each incident trans contact on both partner chromosomes. The distance curve uses off-diagonal pixels and divides
each band by the total area of all possible bin pairs in it, including the shortened last bin.
"""
from itertools import combinations

import cooler
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _trans as T
from _hic import Timer, chromosome_parts, part_of, read_job, select_chroms, write_result
from _qc import LONG_RANGE_BP, band_counts

COLUMNS = ['chrom', 'chrom_length_bp', 'distance_low_bp', 'distance_high_bp', 'distance_mid_bp', 'cis_contacts',
           'cis_possible_bp2', 'cis_probability', 'trans_max', 'trans_aggregate', 'trans_min']
STORED_SCOPE = ('Shares use the stored upper-triangle signal, including the main diagonal. '
                'A doubled main diagonal contributes the stored doubled values to cis.')
WEIGHT_DECISION = ('Read the stored values. Genome-wide balancing multiplies cis pixels on a low-coverage chromosome '
                   'by two factors from that chromosome and trans pixels by only one, which can lower its trans/cis '
                   'ratio, especially for a single-copy X. Use balanced values to reproduce a balanced-map analysis.')


def ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def territory(clr, focal, lengths, baselines, width, p):
    curve, readings = [], []
    for chrom in focal:
        start, end = clr.extent(chrom)
        area = T.cis_grid_area(end - start, clr.binsize, lengths[chrom], width)
        counts = T.cis_counts(clr, chrom, len(area), width)
        low = np.flatnonzero(area > 0) * width
        area, counts = area[area > 0], counts[area > 0]
        maximum, pooled, minimum = baselines[chrom]
        part = pd.DataFrame(dict(chrom=chrom, chrom_length_bp=lengths[chrom], distance_low_bp=low,
                                 distance_high_bp=low + width, distance_mid_bp=low + width / 2,
                                 cis_contacts=counts, cis_possible_bp2=area, cis_probability=counts / area,
                                 trans_max=maximum, trans_aggregate=pooled, trans_min=minimum), columns=COLUMNS)
        curve.append(part)
        plateau = T.plateau(part, float(p['slope_window_factor']), float(p['max_decay_slope']),
                            float(p['min_level_span']), int(p['min_band_contacts']))
        crossing = T.crossing(part, int(p['min_band_contacts']), pooled)
        readings.append({'chrom': chrom, **plateau, **crossing})
    return pd.concat(curve, ignore_index=True), pd.DataFrame(readings)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    width = int(p['cis_distance_bin_width'])
    if clr.binsize is None or width < clr.binsize:
        raise ValueError(f'cis_distance_bin_width={width} needs a fixed bin size of at most {width} bp (got {clr.binsize}); '
                         'give a finer resolution')
    if clr.storage_mode != 'symmetric-upper':
        raise ValueError('cis-trans probability needs a symmetric-upper contact matrix')
    lengths = {c: int(n) for c, n in clr.chromsizes.items()}
    scope = list(clr.chromnames) if p['chroms'] == 'all' else select_chroms(clr, p['chroms'])
    if len(scope) < 2:
        raise ValueError(f'cis-trans probability needs at least two chromosomes; chroms gives {scope}')
    focal = select_chroms(clr, p['cis_chroms']) if p['cis_chroms'] else scope
    if missing := sorted(set(focal) - set(scope)):
        raise ValueError(f'cis_chroms must be in the chroms scope. Missing: {missing}')
    names, totals = T.chromosome_counts(clr)
    index = {c: i for i, c in enumerate(names)}
    floats = totals.dtype.kind == 'f'
    rows = []
    for left, right in combinations(scope, 2):
        count = T.as_number(totals[index[left], index[right]], floats)
        area = lengths[left] * lengths[right]
        rows.append((left, right, count, area, count / area))
    pairs = pd.DataFrame(rows, columns=['chrom1', 'chrom2', 'observed', 'possible_bp2', 'trans_probability'])
    cis_total = T.as_number(sum(totals[index[c], index[c]] for c in scope), floats)
    trans_total = T.as_number(pairs.observed.sum(), floats)
    bin_bp = int(clr.binsize)
    resolved = bin_bp <= LONG_RANGE_BP
    short_cis, long_cis = band_counts(clr, scope, [LONG_RANGE_BP]) if resolved else (None, None)
    parts = chromosome_parts(scope, map_names=names)
    chrom_rows, baselines = [], {}
    for chrom, part in zip(scope, part_of(scope, parts)):
        incident = pairs.loc[pairs.chrom1.eq(chrom) | pairs.chrom2.eq(chrom)]
        partners = incident.chrom1.where(incident.chrom2.eq(chrom), incident.chrom2).to_numpy()
        rates = incident.trans_probability.to_numpy()
        cis = T.as_number(totals[index[chrom], index[chrom]], floats)
        trans = T.as_number(incident.observed.sum(), floats)
        baselines[chrom] = (rates.max(), trans / sum(map(int, incident.possible_bp2)), rates.min())
        chrom_rows.append(dict(chrom=chrom, chromosome_part=part, chrom_length_bp=lengths[chrom], cis=cis, trans=trans,
                               trans_fraction=ratio(trans, cis + trans), trans_over_cis=ratio(trans, cis),
                               ends_share=ratio(2 * cis + trans, 2 * (cis_total + trans_total)),
                               trans_max=rates.max(), trans_aggregate=baselines[chrom][1], trans_min=rates.min(),
                               trans_max_partner=partners[rates.argmax()], trans_min_partner=partners[rates.argmin()]))
    chromosomes = pd.DataFrame(chrom_rows)
    probabilities, readings = territory(clr, focal, lengths, baselines, width, p)
    chromosomes = chromosomes.merge(readings.drop(columns='trans_aggregate'), on='chrom', how='left')
    chromosomes.loc[~chromosomes.chrom.isin(focal), 'ratio_reason'] = 'outside cis_chroms'
    n_measurable = int(readings.last_cis_over_trans.notna().sum())
    n_at_trans = int(readings.last_cis_at_or_below_trans.eq(True).sum())
    auto = chromosomes.loc[chromosomes.chromosome_part.eq('autosomes') & chromosomes.trans_fraction.notna()]
    length_rho = np.nan
    if len(auto) >= 2 and auto.chrom_length_bp.nunique() > 1 and auto.trans_fraction.nunique() > 1:
        length_rho = float(spearmanr(auto.chrom_length_bp, auto.trans_fraction).statistic)
    summary = dict(n_chroms=len(scope), n_focal=len(focal), n_measurable=n_measurable,
                   n_not_measurable=len(focal) - n_measurable, n_cis_reaches_trans=n_at_trans,
                   median_last_cis_over_trans=float(readings.last_cis_over_trans.dropna().median()) if n_measurable else np.nan,
                   trans_fraction=ratio(trans_total, cis_total + trans_total),
                   trans_over_long_cis=ratio(trans_total, long_cis) if resolved else np.nan,
                   short_cis_share=ratio(short_cis, short_cis + long_cis) if resolved else np.nan,
                   length_rho=length_rho, length_rho_n=len(auto))
    tables = {}
    for name, frame in [('probabilities', probabilities), ('trans_pairs', pairs), ('chromosomes', chromosomes),
                        ('summary', pd.DataFrame([summary]))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    rho = f'{length_rho:.3g}' if np.isfinite(length_rho) else 'not estimable'
    said = [f'Cis reached the pooled trans level in the longest measurable band on {n_at_trans}/{n_measurable} '
            f'measurable focal chromosomes. {len(focal) - n_measurable} focal chromosomes had no measurable ratio. '
            'Compare maps at the same distance bands.',
            f'Autosomes: Spearman rho of trans contact share against chromosome length {rho} (n={len(auto)}).']
    for row in chromosomes.itertuples(index=False):
        if row.chromosome_part == row.chrom:
            share = f'{row.trans_fraction:.1%}' if np.isfinite(row.trans_fraction) else 'not estimable'
            over_cis = f'{row.trans_over_cis:.3g}' if np.isfinite(row.trans_over_cis) else 'not estimable'
            said.append(f'{row.chrom}: trans contact share {share}, trans/cis {over_cis}. {WEIGHT_DECISION}')
    said.append(STORED_SCOPE)
    if floats:
        said.append(f'{T.FLOAT_PIXELS}. Shares describe the stored signal.')
    if not resolved:
        said.append(f'The {bin_bp:,} bp bins are wider than the 20 kb boundary. '
                    'For trans_over_long_cis and short_cis_share, give resolution=20000 or finer.')
    elif LONG_RANGE_BP % bin_bp:
        cutoff = ((LONG_RANGE_BP + bin_bp - 1) // bin_bp) * bin_bp
        said.append(f'On the {bin_bp:,} bp grid, the short- and long-range shares split at {cutoff:,} bp '
                    'between bin starts, the first represented distance at or above 20 kb.')
    left_out = [c for c in names if c not in scope]
    notes = []
    if left_out:
        notes.append(f'{len(left_out)} chromosomes of the map are outside chroms={p["chroms"]!r} and left out of the trans '
                     f'baselines: {", ".join(left_out[:12])}{" ..." if len(left_out) > 12 else ""}')
    facts = dict(bin_size=int(clr.binsize), chroms=scope, cis_chroms=focal, chroms_left_out=left_out,
                 cis_distance_bin_width=width, cis_rows=len(probabilities), trans_pairs=len(pairs),
                 cis_contacts_in_scope=cis_total, trans_contacts_in_scope=trans_total,
                 cis_below_20kb=short_cis, cis_at_least_20kb=long_cis, on_these_data=said, seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

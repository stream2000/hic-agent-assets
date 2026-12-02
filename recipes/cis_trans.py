"""cis_trans_probability: one map's cis contact probability per distance band against its trans contact probability
(Lieberman-Aiden et al. 2009 Fig. 2A, on the matrix grid).

Inputs: map. Params: resolution, chroms, cis_chroms, cis_distance_bin_width, and the plateau reading's library choices.

Cis: each stored upper-triangle pixel off the main diagonal (bin-start separation delta > 0) is added to band
(delta x bin size) // width; a band is kept when it holds a positive offset (low + width > bin size) and its midpoint lies
inside the chromosome; probability = contacts / ((chromosome length - midpoint) x width), contacts per bp^2. Trans: the
raw contacts between two chromosomes / (length1 x length2). Per chromosome the trans baselines are the largest, the
pooled (summed contacts / summed areas), the smallest of its pairs and the mean over all pairs, partners named by the
trans probability. Plateau and crossing (cis_trans_plateau): see measures/cis_trans_probability.yaml. Core set
cis_trans_probability and cis_trans_plateau, logic unchanged.

Outputs: probabilities.tsv, trans_pairs.tsv, trans_baselines.tsv, plateau.tsv, cis_vs_trans.tsv, summary.tsv."""
from itertools import combinations

import cooler
import numpy as np
import pandas as pd

import _trans as T
from _hic import Timer, read_job, select_chroms, write_result

COLUMNS = ['chrom', 'chrom_length_bp', 'distance_low_bp', 'distance_high_bp', 'distance_mid_bp', 'cis_contacts',
           'cis_possible_bp2', 'cis_probability', 'trans_max', 'trans_aggregate', 'trans_min', 'trans_mean']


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
    trans_mean = pairs.trans_probability.mean()
    baselines, partners = {}, {}
    for chrom in scope:
        incident = pairs.loc[pairs.chrom1.eq(chrom) | pairs.chrom2.eq(chrom)]
        other = incident.chrom1.where(incident.chrom2.eq(chrom), incident.chrom2).to_numpy()
        partners[chrom] = (other[int(np.argmax(incident.trans_probability.to_numpy()))],
                           other[int(np.argmin(incident.trans_probability.to_numpy()))])
        baselines[chrom] = (incident.trans_probability.max(),
                            incident.observed.sum() / sum(map(int, incident.possible_bp2)),
                            incident.trans_probability.min(), trans_mean)
    curve = []
    for chrom in focal:
        start, end = clr.extent(chrom)
        n_bands = 1 + (end - start - 1) * clr.binsize // width
        counts = T.cis_counts(clr, chrom, n_bands, width)
        lows = np.arange(n_bands, dtype=np.int64) * width
        mids = lows + width / 2
        keep = (lows + width > clr.binsize) & (mids < lengths[chrom])
        for low, mid, count in zip(lows[keep], mids[keep], counts[keep]):
            area = (lengths[chrom] - mid) * width
            curve.append((chrom, lengths[chrom], low, low + width, mid, count, area, count / area, *baselines[chrom]))
    probabilities = pd.DataFrame(curve, columns=COLUMNS)
    base = pd.DataFrame([(c, *s, *partners[c]) for c, s in baselines.items()],
                        columns=['chrom', 'trans_max', 'trans_aggregate', 'trans_min', 'trans_mean', 'trans_max_partner',
                                 'trans_min_partner'])
    levelling, crossings = [], []
    for chrom, part in probabilities.groupby('chrom', sort=False):
        levelling.append({'chrom': chrom, **T.plateau(part, float(p['slope_window_factor']), float(p['max_decay_slope']),
                                                       float(p['min_level_span']), int(p['min_band_contacts']))})
        crossings.append({'chrom': chrom, **T.crossing(part, int(p['min_band_contacts']))})
    plateau, vs = pd.DataFrame(levelling), pd.DataFrame(crossings)
    cis_total = T.as_number(sum(totals[index[c], index[c]] for c in scope), floats)
    trans_total = T.as_number(pairs.observed.sum(), floats)
    summary = dict(trans_mean=trans_mean, n_chroms=len(scope), n_focal=len(focal),
                   cis_fraction=cis_total / (cis_total + trans_total) if cis_total + trans_total else np.nan,
                   median_last_cis_over_trans=float(vs.last_cis_over_trans.median()) if len(vs) else np.nan)
    tables = {}
    for name, frame in [('probabilities', probabilities), ('trans_pairs', pairs), ('trans_baselines', base),
                        ('plateau', plateau), ('cis_vs_trans', vs), ('summary', pd.DataFrame([summary]))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    left_out = [c for c in clr.chromnames if c not in scope]
    facts = dict(bin_size=int(clr.binsize), chroms=scope, cis_chroms=focal, chroms_left_out=left_out,
                 cis_distance_bin_width=width, cis_rows=len(probabilities), trans_pairs=len(pairs),
                 cis_contacts_in_scope=cis_total, trans_contacts_in_scope=trans_total, seconds=timer.seconds(),
                 counts='raw counts (no balancing): stored upper-triangle pixels, main diagonal excluded from the cis bands',
                 plateau_rule=(f'local log-log slope over bands within x{p["slope_window_factor"]}, plateau from the first '
                               f'band whose slope stays >= -{p["max_decay_slope"]} up to the last band with '
                               f'{p["min_band_contacts"]} contacts, over a span >= {p["min_level_span"]}x (library choices)'))
    notes = [f'{T.FLOAT_PIXELS}; cis_contacts and observed are those sums'] if floats else []
    if left_out:
        notes.append(f'{len(left_out)} chromosomes of the map are outside chroms={p["chroms"]!r} and left out of the trans '
                     f'baselines: {", ".join(left_out[:12])}{" ..." if len(left_out) > 12 else ""}')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

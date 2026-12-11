"""compartment_split_half: within-map reproducibility of one map's A/B reading. The map's read pairs are split at random
into two halves (_split.halves: binomial thinning of every cis pixel, each half ICE-balanced per chromosome like the
source; the same halves map_halves writes for a seed);
E1 is computed on each half with the compartment_eigenvector routine and parameters; the halves' signs are compared
bin by bin; and the saddle is read held out (classes from one half's E1, contacts of the other half) beside the
in-sample saddle of each half (classes and contacts from the same half).

Inputs: map (cooler URI); genes and peaks optional (orientation gene_density / peaks, as compartment_eigenvector).
References: gc, arms. Params: the compartment_eigenvector parameters (chroms, view, orientation, weight, n_eigs, axis,
ignore_diags, clip_percentile: view is where E1 is decomposed), the compartment_strength grouping (saddle_view: its view,
n_groups, qrange, corner_fraction, min_diag) and seed.

Outputs: halves.tsv (chrom start end E1_half1 E1_half2: each half's E1 per bin); split.tsv (one row: sign_agreement,
bins_compared, heldout_strength = mean of half1->half2 and half2->half1 with its chromosome-block interval
(heldout_low, heldout_high), the two directions, insample_strength = mean of each half read on its own classes, contacts
per half, seed); by_chrom.tsv (per chromosome: sign agreement, bins, and the corner sums and counts of both held-out
directions under the genome groups, which add up to the held-out strength);
by_distance.tsv (the same over all cis distances and in each decade band, as strength_by_distance). Files half1 and half2: the
balanced halves (cooler), for any later reading that needs discover-on-one-half, read-on-the-other."""
import cooler
import numpy as np
import pandas as pd

from _compartment import eigenvector
from _hic import Timer, chromosome_parts, read_job, select_chroms, write_result
from _corner import GENOME_SUMS, corner_product, heldout_strength
from _saddle import saddle_tables
from _stats import block_interval
from _split import halves as split_halves, sign_agreement

SADDLE_KEYS = ('chroms', 'n_groups', 'qrange', 'corner_fraction', 'min_diag')


def chance_agreement(e1_a, e1_b):
    """(the sign agreement two halves give by chance from their A shares alone, pA1 pA2 + pB1 pB2; Cohen's kappa of
    the two halves' signs: agreement beyond that chance, 1 every bin, 0 chance) over the bins with a sign in both."""
    a, b = np.asarray(e1_a, float), np.asarray(e1_b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    if not ok.any():
        return float('nan'), float('nan')
    fa, fb = a[ok] > 0, b[ok] > 0
    chance = float(fa.mean() * fb.mean() + (1 - fa.mean()) * (1 - fb.mean()))
    agree = float((fa == fb).mean())
    return chance, ((agree - chance) / (1 - chance) if chance < 1 else float('nan'))


def _strength(path, track, p, arms):
    """({chrom: its GENOME_SUMS}, {(band, low_bp, high_bp): strength}, {key: why not evaluable}) of the map at `path`
    grouped by `track` (column E1): the per-chromosome corner sums under the genome groups (they add up to the genome
    strength) and strength_by_distance."""
    sp = {k: p[k] for k in SADDLE_KEYS}
    sp.update(view=p['saddle_view'], weight='weight', classes='corners', distance_bands=[], track_column='E1')
    tables, _, _ = saddle_tables(cooler.Cooler(path), track, sp, arms)
    by_chrom, distance = tables['by_chrom'], tables['strength_by_distance']
    d_key = list(zip(distance['band'], distance['low_bp'], distance['high_bp']))
    return ({r['chrom']: [r[c] for c in GENOME_SUMS] for r in by_chrom.to_dict('records')},
            dict(zip(d_key, distance['strength_product'])), dict(zip(d_key, distance['not_evaluable'])))


def _by(key_names, held, insample, why=()):
    """Rows of held-out (mean of both directions, and each) and in-sample strength (mean of both halves) per key; a key
    with no held-out strength says why (not_evaluable: the saddle's reason in each direction)."""
    (h12, h21), (i11, i22) = held, insample
    rows = []
    for key in h12:
        with np.errstate(invalid='ignore'):
            held_out = np.nanmean([h12[key], h21[key]]) if np.isfinite([h12[key], h21[key]]).any() else np.nan
        said = [str(w.get(key) or '') for w in why]
        rows.append({**dict(zip(key_names, key)), 'heldout_strength': held_out,
                     'heldout_strength_1to2': h12[key], 'heldout_strength_2to1': h21[key],
                     'insample_strength': np.nanmean([i11[key], i22[key]]) if np.isfinite([i11[key], i22[key]]).any()
                     else np.nan,
                     'not_evaluable': '; '.join(dict.fromkeys(x for x in said if x and x != 'nan'))
                     if not np.isfinite(held_out) else ''})
    return pd.DataFrame(rows)


def _half_e1(task):
    """Compute E1 of one balanced half cooler; returns (track_df, half_fact_dict, notes_list)."""
    i, path, chroms, flags, p, references, genes, peaks, counts = task
    half = cooler.Cooler(path)
    bad = [c for c, ok in zip(half.chromnames, flags) if not ok and c in chroms] if flags else []
    e1p = dict(p, weight='weight')
    table, _, e_notes, summary = eigenvector(half, e1p, references, genes, bad_chroms=bad, peaks_path=peaks)
    track = table[['chrom', 'start', 'end', 'E1']].copy()
    fact = {'half': i, 'contacts': sum(c[f'half{i}'] for c in counts.values()),
            'ice_nonconverged': bad, 'median_gc_rho': summary.get('median_gc_rho'),
            'regions_weak': summary.get('regions_weak')}
    # the regions whose axis is weakly oriented on a half (the eigenvector's own note on GC rho)
    notes = [f'half {i}: {n}' for n in e_notes if 'below 0.2' in n][:1]
    return track, fact, notes


def _strength_task(task):
    """Run _strength for one (half_path, track) pair in a worker."""
    path, track, p, arms = task
    return _strength(path, track, p, arms)


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    nproc = max(1, int(job.get('nproc', 1)))
    clr = cooler.Cooler(job['inputs']['map'])
    weight = str(p['weight'])
    chroms = select_chroms(clr, p['chroms'])
    paths, counts, converged, kw = split_halves(clr, chroms, p['seed'], out, weight=weight, nproc=nproc)
    e1_tasks = [(i, path, chroms, converged.get(i) or [], p, job['references'], job['inputs'].get('genes'),
                 job['inputs'].get('peaks'), counts) for i, path in enumerate(paths, 1)]
    if nproc >= 2:
        import multiprocess
        with multiprocess.get_context('spawn').Pool(2) as pool:
            e1_results = pool.map(_half_e1, e1_tasks, chunksize=1)
    else:
        e1_results = [_half_e1(t) for t in e1_tasks]
    tracks = [r[0] for r in e1_results]
    half_facts = [r[1] for r in e1_results]
    notes = [n for r in e1_results for n in r[2]]
    halves = tracks[0].rename(columns={'E1': 'E1_half1'}).merge(
        tracks[1].rename(columns={'E1': 'E1_half2'}), on=['chrom', 'start', 'end'], how='outer')
    order = {ch: k for k, ch in enumerate(chroms)}
    halves = (halves.assign(_order=halves.chrom.map(order)).sort_values(['_order', 'start'])
              .drop(columns='_order').reset_index(drop=True))
    halves.to_csv(out / 'halves.tsv', sep='\t', index=False, float_format='%.10g')
    arms = job['references'].get('arms')
    saddle_tasks = [
        (paths[1], tracks[0], p, arms),     # classes from half 1, contacts of half 2
        (paths[0], tracks[1], p, arms),     # classes from half 2, contacts of half 1
        (paths[0], tracks[0], p, arms),     # in-sample: half 1
        (paths[1], tracks[1], p, arms),     # in-sample: half 2
    ]
    if nproc >= 2:
        import multiprocess
        with multiprocess.get_context('spawn').Pool(min(nproc, 4)) as pool:
            (c12, d12, w12), (c21, d21, w21), (c11, di11, _), (c22, di22, _) = pool.map(
                _strength_task, saddle_tasks, chunksize=1)
    else:
        (c12, d12, w12), (c21, d21, w21), (c11, di11, _), (c22, di22, _) = [_strength_task(t) for t in saddle_tasks]
    _by(['band', 'low_bp', 'high_bp'], (d12, d21), (di11, di22), (w12, w21)).to_csv(
        out / 'by_distance.tsv', sep='\t', index=False, float_format='%.6g')
    n_sums = len(GENOME_SUMS)

    def sums(table, members):
        return np.sum([table.get(c, [0.] * n_sums) for c in members], axis=0)

    parts = chromosome_parts(chroms, map_names=clr.chromnames) or {'all selected contigs': chroms}
    summaries = []
    for name, members in parts.items():
        one = halves[halves.chrom.isin(members)]
        agreement, n_bins = sign_agreement(one.E1_half1, one.E1_half2)
        chance, kappa = chance_agreement(one.E1_half1, one.E1_half2)
        blocks = [c for c in members if c in c12 and c in c21
                  and all(np.isfinite(v).all() and all(v[1::2]) for v in (c12[c], c21[c]))]
        totals = np.array([c12[c] + c21[c] for c in blocks], float).reshape(len(blocks), 2 * n_sums)
        held = block_interval(totals, lambda rows: [heldout_strength(row) for row in rows], blocks=blocks)
        h12, h21 = (corner_product(sums(c, blocks))[0] if blocks else np.nan for c in (c12, c21))
        i11, i22 = (corner_product(sums(c, members))[0] for c in (c11, c22))
        summaries.append({'part': name, 'chroms': ', '.join(members), 'sign_agreement': agreement,
                          'bins_compared': n_bins, 'chance_agreement': chance, 'sign_kappa': kappa,
                          'heldout_strength': held['estimate'],
                          'heldout_low': held['low'], 'heldout_high': held['high'],
                          'heldout_strength_1to2': h12, 'heldout_strength_2to1': h21,
                          'insample_strength': np.nanmean([i11, i22]),
                          'contacts_half1': sum(counts[c]['half1'] for c in members),
                          'contacts_half2': sum(counts[c]['half2'] for c in members), 'seed': int(p['seed'])})
    pd.DataFrame(summaries[:1]).to_csv(out / 'split.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(summaries).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.6g')
    per = []
    primary = next(iter(parts.values()))
    for chrom in chroms:
        one = halves[halves.chrom == chrom]
        a, n = sign_agreement(one['E1_half1'], one['E1_half2'])
        per.append({'chrom': chrom, 'primary_part': chrom in primary, 'sign_agreement': a, 'bins_compared': n,
                    'sign_kappa': chance_agreement(one['E1_half1'], one['E1_half2'])[1],
                    **{f'{k}_{d}': v for d, sums in (('1to2', c12), ('2to1', c21))
                       for k, v in zip(GENOME_SUMS, sums.get(chrom, [np.nan] * n_sums))},
                    'heldout_strength': heldout_strength(c12.get(chrom, [0] * n_sums) + c21.get(chrom, [0] * n_sums))})
    pd.DataFrame(per).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.6g')
    facts = {'chroms': chroms, 'seed': int(p['seed']), 'balance': kw, 'counts_by_chrom': counts, 'halves': half_facts,
             **{key: summaries[0][key] for key in ('sign_agreement', 'bins_compared', 'chance_agreement', 'sign_kappa')},
             'seconds': timer.seconds(),
             'tool': 'binomial thinning of cis pixels (numpy PCG64); each half cooler balance --cis-only with the source '
                     'filter settings; E1 by cooltools eigs_cis per region (compartment_eigenvector routine); saddle by '
                     'the compartment_strength routine (cooltools 0.7.0 expected_cis + saddle)'}
    write_result(job, tables={'split': out / 'split.tsv', 'halves': out / 'halves.tsv', 'by_chrom': out / 'by_chrom.tsv',
                              'parts': out / 'parts.tsv', 'by_distance': out / 'by_distance.tsv'},
                 files={'half1': paths[0], 'half2': paths[1]}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

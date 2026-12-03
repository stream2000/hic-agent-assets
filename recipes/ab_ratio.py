"""ab_contact_ratio: for every bin, log2 of its mean cis O/E with A bins minus log2 of its mean cis O/E with B bins
(Johnstone et al. 2020, Cell 182:1474, STAR Methods: 100 kb windows, cis O/E normalised per diagonal, classes from a
fixed baseline so every specimen is scored against the same A/B bins).

Inputs: map (cooler URI); classes: a table chrom/start/end/<class_column>; a bin is A where the column is > 0, B where
< 0 (an E1 track), unclassed where 0 or missing.
Params: chroms, weight, ignore_diags, class_column, min_partners.

Outputs: ab_ratio.tsv per bin (chrom start end class score to_A to_B), summary.tsv one row (per class: mean, median and
mean absolute score, the number of bins, and the mean log2 O/E of its bins with A and with B: <class>_to_A,
<class>_to_B, whose difference is the class's mean score)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, chromosome_parts, prepare_weights, read_job, select_chroms, weight_scope, write_result


def diagonal_oe(M, ignore):
    n = M.shape[0]
    OE = np.full_like(M, np.nan)
    for d in range(ignore, n):
        diag = np.diagonal(M, d)
        mean = np.nanmean(diag) if np.isfinite(diag).any() else np.nan
        if not np.isfinite(mean) or mean <= 0:
            continue
        idx = np.arange(n - d)
        OE[idx, idx + d] = diag / mean
        OE[idx + d, idx] = diag / mean
    return OE


def summarize(table):
    summary = {}
    for cls in ('A', 'B'):
        s = table.loc[(table['class'] == cls) & table.score.notna(), 'score']
        summary[f'{cls}_mean'] = float(s.mean())
        summary[f'{cls}_median'] = float(s.median())
        summary[f'{cls}_mean_abs'] = float(s.abs().mean())
        summary[f'{cls}_bins'] = int(s.size)
    summary['segregation'] = summary['A_mean'] - summary['B_mean']
    summary['n_bins_one_sided'] = int(table['one_sided'].sum()) if 'one_sided' in table else 0
    for cls in ('A', 'B'):
        # the two terms of the score on the same bins (score = log2 to_A - log2 to_B), so a change in a class's mean
        # score can be read as a change of its contacts with A, with B, or both
        scored = (table['class'] == cls) & table.score.notna()
        for to in ('A', 'B'):
            summary[f'{cls}_to_{to}'] = float(np.log2(table.loc[scored, f'to_{to}']).mean()) if scored.any() else np.nan
    return summary


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    chroms = select_chroms(clr, p['chroms'])
    clr, weight, bad, recovery, notes = prepare_weights(
        clr, p['weight'], chroms, job.get('tmp', out), job.get('nproc', 1), scope=p.get('balance_scope'))
    classes = pd.read_csv(job['inputs']['classes'], sep='\t')
    classes['chrom'] = classes.chrom.astype(str)
    col = p['class_column']
    rows = []
    for chrom in chroms:
        bins = clr.bins().fetch(chrom)[['chrom', 'start', 'end']].reset_index(drop=True)
        bins['chrom'] = bins.chrom.astype(str)
        part = bins.merge(classes[['chrom', 'start', 'end', col]], on=['chrom', 'start', 'end'], how='left')
        value = part[col].to_numpy(float)
        is_a, is_b = value > 0, value < 0
        M = clr.matrix(balance=weight).fetch(chrom).astype(float)
        OE = diagonal_oe(M, int(p['ignore_diags']))
        with np.errstate(invalid='ignore', divide='ignore'):
            to_a = np.nanmean(np.where(is_a[None, :], OE, np.nan), axis=1)
            to_b = np.nanmean(np.where(is_b[None, :], OE, np.nan), axis=1)
            n_a = np.sum(np.isfinite(OE) & is_a[None, :], axis=1)
            n_b = np.sum(np.isfinite(OE) & is_b[None, :], axis=1)
            score = np.log2(to_a) - np.log2(to_b)
        enough = (n_a >= int(p['min_partners'])) & (n_b >= int(p['min_partners']))
        score[~enough] = np.nan
        # a bin whose contacts to one class are all zero has no finite log ratio: left out of the score and counted
        # (an infinite score would make the means of the whole sample infinite)
        one_sided = enough & ~np.isfinite(score) & np.isfinite(to_a) & np.isfinite(to_b)
        score[one_sided] = np.nan
        label = np.where(is_a, 'A', np.where(is_b, 'B', ''))
        rows.append(pd.DataFrame({'chrom': part.chrom, 'start': part.start, 'end': part.end, 'class': label,
                                  'score': score, 'to_A': to_a, 'to_B': to_b,
                                  'ice_nonconverged': chrom in bad, 'one_sided': one_sided}))
    columns = ['chrom', 'start', 'end', 'class', 'score', 'to_A', 'to_B', 'ice_nonconverged', 'one_sided']
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    if not rows:
        notes.append('The chromosome selection is empty. Give chroms=all or select contigs by name to read this map.')
    table.to_csv(out / 'ab_ratio.tsv', sep='\t', index=False, float_format='%.6g')
    parts = chromosome_parts(chroms, map_names=clr.chromnames) or {'all selected contigs': chroms}
    summaries = []
    for name, members in parts.items():
        one = table[table.chrom.isin(members)]
        summary = summarize(one)
        if bad:
            clean = summarize(one[~one.ice_nonconverged])
            summary.update({f'{k}_excluding_nonconverged': v for k, v in clean.items()})
        scores = one.score.dropna()
        summaries.append({'part': name, 'chroms': ', '.join(members),
                          'score_min': scores.min(), 'score_max': scores.max(), **summary})
    one_sided = table[table.one_sided.astype(bool)]
    if len(one_sided):
        where = one_sided.chrom.value_counts()
        notes.append(f'{len(one_sided)} bins have zero mean O/E to A or B and no finite score: '
                     + ', '.join(f'{c} {n}' for c, n in where.items()))
    pd.DataFrame(summaries[:1]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(summaries).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.6g')
    facts = {'bin_size': int(clr.binsize), 'chroms': chroms, 'class_track': p.get('class_label'),
             'seconds': timer.seconds(), 'weight_used': weight, 'weight_recovery': recovery, 'weight_scope': weight_scope(clr, weight),
             'ice_nonconverged_chromosomes': bad,
             'definition': 'score = log2(mean O/E to A bins) - log2(mean O/E to B bins), same chromosome, O/E per diagonal '
                           f'of the {weight}-balanced map, diagonals < {p["ignore_diags"]} left out'}
    write_result(job, tables={'ab_ratio': out / 'ab_ratio.tsv', 'summary': out / 'summary.tsv', 'parts': out / 'parts.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

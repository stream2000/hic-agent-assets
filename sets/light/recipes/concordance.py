"""e1_concordance: how alike the samples' compartment tracks are, and how many bins switch A/B between them.

Inputs: tracks: [{label, path, group, unit}] E1 tables; reference (optional): a baseline track table (column E1).
Params: column, method (pearson|spearman, for the matrix and clustering), linkage (complete|average),
reference_condition (optional: the condition whose samples each sample is compared with one by one), window (optional,
bp: the per-window table).

Every pairwise number is over the bins whose E1 is finite and non-zero in both tracks (a bin with E1 exactly 0 has no
A/B sign; old compartment_compare zero=exclude).

Outputs:
- pairs.tsv: every unordered pair: n, Pearson r, fraction of bins whose sign differs (old pc1_correlation and
  compartment_switching pair values), Spearman rho, and the median over chromosomes of the per-chromosome r and rho;
- by_chrom.tsv: every pair and chromosome: n, Pearson r, Spearman rho (scipy spearmanr), switched fraction;
- by_window.tsv (window set, in bp): every pair, chromosome and window of `window` bp along it (bins by start, from
  0): n, Pearson r and switched fraction over the bins valid in both (r with 3 bins or more), where one stretch of a
  chromosome changed and the whole-chromosome r averages it with the rest;
- by_condition.tsv: one row per sample and condition: the median (min, max, n) Pearson r of the sample's E1 with that
  condition's samples, itself and its own unit left out (how alike a sample is to each condition, and within its own);
- class_switches.tsv: every ordered pair (from, to): bins A in `from` that are B in `to`, and B to A;
- correlation.tsv and clustering.tsv: the sample x sample matrix (`method`) and the leaf order of hierarchical clustering
  on 1 - r (`linkage`);
- by_sample.tsv: per sample, the mean r and mean switched fraction against the samples of `reference_condition`,
  leaving out the sample itself and every sample of the same biological unit (so a reference sample is not compared
  with itself or its own replicate library), and n_compared; when the reference condition has a single unit, its
  libraries are compared with the unit's other libraries (same_unit_only true);
- agreement.tsv (with `reference`): per sample against the baseline track: same sign, A->B, B->A, r. A member of the
  baseline is part of it, so its agreement is higher by construction (the facts say which samples are members).
- with `reference_condition`, the switching that replicates agree on:
  consensus_bins.tsv: per bin and condition, A when every sample of the condition has E1 > 0 there, B when every one
  has E1 < 0, mixed when they disagree (missing when a sample has no value); a condition with one sample takes its sign
  (consistency unchecked, said in the facts);
  consensus_switches.tsv: per other condition against the reference condition: bins starting A (consistent A in the
  reference) that stay A, go B or become mixed, the same from B (retention by starting class); the switched fraction
  among bins consistent in both conditions; beside it the switched fraction of the condition-mean sign among the weak
  bins (mixed in either condition) and over every bin (the plain mean-sign reading); and the share of mixed bins in each
  condition, the noise floor of a replicate-consistent switch;
  switching_by_strength.tsv: the condition-mean-sign switched fraction by quintile of the reference condition's mean
  |E1| (where switching concentrates). Group values, one row per condition: not sent to compare."""
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from _hic import Timer, read_job, write_result

QUINTILES = 5


def consensus(values):
    """Per bin: 'A' / 'B' when every column is > 0 / < 0, 'mixed' when they disagree, 'missing' when one is not finite
    or exactly 0 (no sign)."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v).all(axis=1) & (v != 0).all(axis=1)
    pos, neg = (v > 0).all(axis=1), (v < 0).all(axis=1)
    return np.where(~ok, 'missing', np.where(pos, 'A', np.where(neg, 'B', 'mixed')))


def consensus_tables(wide, groups, ref_cond):
    """(bins, switches, by_strength, single) for every condition against ref_cond (see the module docstring)."""
    conds = sorted(set(groups.values()), key=lambda c: (c != ref_cond, c))
    members = {c: [l for l in wide.columns if groups[l] == c] for c in conds}
    cls = {c: consensus(wide[members[c]].to_numpy(float)) for c in conds}
    mean = {c: wide[members[c]].where(wide[members[c]] != 0).mean(axis=1, skipna=False).to_numpy(float) for c in conds}
    bins = wide.index.to_frame(index=False)
    for c in conds:
        bins[f'class_{c}'] = cls[c]
        bins[f'mean_E1_{c}'] = mean[c]
    rows, strength = [], []
    r = cls[ref_cond]
    for c in conds:
        if c == ref_cond:
            continue
        k = cls[c]
        both = (r != 'missing') & (k != 'missing')
        row = {'condition': c, 'reference_condition': ref_cond, 'n_samples_reference': len(members[ref_cond]),
               'n_samples_condition': len(members[c]), 'bins_with_class_in_both': int(both.sum())}
        for start in ('A', 'B'):
            other = 'B' if start == 'A' else 'A'
            n = int((both & (r == start)).sum())
            stay, go, mixed = (int((both & (r == start) & (k == x)).sum()) for x in (start, other, 'mixed'))
            row.update({f'n_start_{start}': n, f'{start}_retained': stay / n if n else np.nan,
                        f'{start}_to_{other}': go / n if n else np.nan, f'{start}_to_mixed': mixed / n if n else np.nan,
                        f'n_{start}_to_{other}': go})
        consistent = both & np.isin(r, ['A', 'B']) & np.isin(k, ['A', 'B'])
        switched = consistent & (r != k)
        ms = np.isfinite(mean[ref_cond]) & np.isfinite(mean[c]) & (mean[ref_cond] != 0) & (mean[c] != 0)
        flip = ms & ((mean[ref_cond] > 0) != (mean[c] > 0))
        weak = ms & ((r == 'mixed') | (k == 'mixed'))
        row.update({'consistent_bins': int(consistent.sum()), 'n_switched_consistent': int(switched.sum()),
                    'switched_consistent': switched.sum() / consistent.sum() if consistent.sum() else np.nan,
                    'weak_bins': int(weak.sum()),
                    'switched_mean_sign_weak': (flip & weak).sum() / weak.sum() if weak.sum() else np.nan,
                    'switched_mean_sign_all': flip.sum() / ms.sum() if ms.sum() else np.nan,
                    'mixed_share_reference': float((r == 'mixed').sum() / (r != 'missing').sum()) if (r != 'missing').any() else np.nan,
                    'mixed_share_condition': float((k == 'mixed').sum() / (k != 'missing').sum()) if (k != 'missing').any() else np.nan})
        rows.append(row)
        strength_ref = np.abs(mean[ref_cond])
        usable = ms & np.isfinite(strength_ref)
        if usable.sum() >= QUINTILES:
            edges = np.quantile(strength_ref[usable], np.linspace(0, 1, QUINTILES + 1))
            q = np.clip(np.searchsorted(edges, strength_ref, side='right') - 1, 0, QUINTILES - 1)
            for i in range(QUINTILES):
                m = usable & (q == i)
                strength.append({'condition': c, 'reference_condition': ref_cond, 'quintile': i + 1,
                                 'abs_E1_low': float(edges[i]), 'abs_E1_high': float(edges[i + 1]), 'bins': int(m.sum()),
                                 'switched_mean_sign': float((flip & m).sum() / m.sum()) if m.sum() else np.nan,
                                 'mixed_share_either': float((m & ((r == 'mixed') | (k == 'mixed'))).sum() / m.sum())
                                 if m.sum() else np.nan})
    single = [c for c in conds if len(members[c]) == 1]
    return bins, pd.DataFrame(rows), pd.DataFrame(strength), single


def valid(a, b):
    return np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)


def pair_values(a, b):
    ok = valid(a, b)
    x, y = a[ok], b[ok]
    r = float(np.corrcoef(x, y)[0, 1]) if ok.sum() > 2 else float('nan')
    return int(ok.sum()), r, float(((x > 0) != (y > 0)).mean()) if ok.sum() else float('nan')


def spearman(a, b):
    ok = valid(a, b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 2 else float('nan')


def chrom_values(a, b, chrom, chroms):
    """Per chromosome: n, Pearson r, Spearman rho and switched fraction over the bins valid in both tracks."""
    rows = []
    for c in chroms:
        m = chrom == c
        n, r, sw = pair_values(a[m], b[m])
        rows.append({'chrom': c, 'n': n, 'pearson': r, 'spearman': spearman(a[m], b[m]), 'frac_switched': sw})
    return rows


def window_values(a, b, chrom, start, chroms, window):
    """Per chromosome and window of `window` bp (bins by start): n, Pearson r, switched fraction."""
    rows = []
    for c in chroms:
        m = chrom == c
        w = start[m] // window
        for k in np.unique(w):
            sel = w == k
            n, r, sw = pair_values(a[m][sel], b[m][sel])
            rows.append({'chrom': c, 'start': int(k * window), 'end': int((k + 1) * window), 'n': n, 'pearson': r,
                         'frac_switched': sw})
    return rows


def switch_rates(a, b):
    ok = valid(a, b)
    fa, fb = a[ok] > 0, b[ok] > 0
    na, nb = int(fa.sum()), int((~fa).sum())
    nab, nba = int((fa & ~fb).sum()), int((~fa & fb).sum())
    return {'n_valid': int(ok.sum()), 'n_from_A': na, 'n_A_to_B': nab, 'frac_A_to_B': nab / na if na else np.nan,
            'n_from_B': nb, 'n_B_to_A': nba, 'frac_B_to_A': nba / nb if nb else np.nan}


def condition_r(pairs, labels, groups, units, ref_cond=None):
    """(table, notes): one row per sample and condition, the Pearson r of the sample's E1 with that condition's samples
    (itself and its own unit left out): median, min, max and how many; and per condition pair the median over samples."""
    r = {}
    for row in pairs.itertuples(index=False):
        r[(row.sample_a, row.sample_b)] = r[(row.sample_b, row.sample_a)] = row.pearson
    conds = list(dict.fromkeys(([ref_cond] if ref_cond in groups.values() else []) + [groups[l] for l in labels]))
    rows = []
    for s in labels:
        for c in conds:
            vals = [r[(s, m)] for m in labels if groups[m] == c and m != s and units[m] != units[s]
                    and np.isfinite(r.get((s, m), np.nan))]
            rows.append({'sample': s, 'condition': groups[s], 'against': c, 'n': len(vals),
                         'median_r': float(np.median(vals)) if vals else np.nan,
                         'min_r': float(np.min(vals)) if vals else np.nan, 'max_r': float(np.max(vals)) if vals else np.nan})
    table = pd.DataFrame(rows)
    notes = []
    if len(conds) > 1 and len(table):
        parts = []
        for c in conds:
            for a in conds:
                v = table[(table.condition == c) & (table.against == a)].median_r.dropna()
                if len(v):
                    parts.append(f'{c} with {a} {v.median():.3f}' + (f' ({v.min():.3f}-{v.max():.3f})' if len(v) > 1 else ''))
        notes.append('E1 Pearson r of each sample with the samples of each condition (itself and its own unit left out), '
                     'median over the samples of a condition (range): ' + '; '.join(parts)
                     + '. Per sample: by_condition.tsv.')
    return table, notes


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['column']
    items = job['inputs']['tracks']
    groups = {it['label']: it.get('group', '') for it in items}
    units = {it['label']: it.get('unit') or it['label'] for it in items}
    controls = {it['label']: it.get('pair_with') or '' for it in items}
    frames = []
    for item in items:
        t = pd.read_csv(item['path'], sep='\t', usecols=['chrom', 'start', 'end', col])
        t['chrom'] = t.chrom.astype(str)
        frames.append(t.set_index(['chrom', 'start', 'end'])[col].rename(item['label']))
    wide = pd.concat(frames, axis=1)
    labels = list(wide.columns)
    arr = {l: wide[l].to_numpy(float) for l in labels}

    chrom = wide.index.get_level_values('chrom').to_numpy(str)
    chroms = list(dict.fromkeys(chrom))
    rows, chrom_rows = [], []
    for a, b in combinations(labels, 2):
        n, r, sw = pair_values(arr[a], arr[b])
        per = [x for x in chrom_values(arr[a], arr[b], chrom, chroms) if x['n']]
        rho = [x['spearman'] for x in per if np.isfinite(x['spearman'])]
        cr = [x['pearson'] for x in per if np.isfinite(x['pearson'])]
        rows.append({'sample_a': a, 'condition_a': groups[a], 'sample_b': b, 'condition_b': groups[b],
                     'same_unit': units[a] == units[b], 'n': n, 'pearson': r, 'frac_switched': sw,
                     'spearman': spearman(arr[a], arr[b]), 'n_chroms': len(cr),
                     'median_chrom_pearson': float(np.median(cr)) if cr else np.nan,
                     'median_chrom_spearman': float(np.median(rho)) if rho else np.nan})
        chrom_rows += [{'sample_a': a, 'sample_b': b, **x} for x in per]
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.10g')
    pd.DataFrame(chrom_rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.10g')
    window = p.get('window')
    if window is not None:
        window = int(window)
        if window <= 0:
            raise ValueError(f'window is a positive size in bp or null, got {window}')
        start = wide.index.get_level_values('start').to_numpy(np.int64)
        win_rows = [{'sample_a': a, 'condition_a': groups[a], 'sample_b': b, 'condition_b': groups[b], **x}
                    for a, b in combinations(labels, 2) for x in window_values(arr[a], arr[b], chrom, start, chroms, window)]
        pd.DataFrame(win_rows, columns=['sample_a', 'condition_a', 'sample_b', 'condition_b', 'chrom', 'start', 'end', 'n',
                                        'pearson', 'frac_switched']).to_csv(out / 'by_window.tsv', sep='\t', index=False,
                                                                            float_format='%.10g')
    by_condition, condition_lines = condition_r(pairs, labels, groups, units, p.get('reference_condition'))
    by_condition.to_csv(out / 'by_condition.tsv', sep='\t', index=False, float_format='%.10g')
    rows = [{'sample_from': a, 'condition_from': groups[a], 'sample_to': b, 'condition_to': groups[b],
             **switch_rates(arr[a], arr[b])} for a, b in permutations(labels, 2)]
    pd.DataFrame(rows).to_csv(out / 'class_switches.tsv', sep='\t', index=False, float_format='%.10g')

    masked = wide.where(wide != 0)
    corr = masked.corr(method=p['method'], min_periods=100)
    corr.to_csv(out / 'correlation.tsv', sep='\t', float_format='%.4f')
    dist = 1 - corr.fillna(0).to_numpy()
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2
    Z = linkage(squareform(np.clip(dist, 0, None), checks=False), method=p['linkage'])
    order = dendrogram(Z, no_plot=True, labels=labels)['ivl']
    pd.DataFrame({'order': range(1, len(order) + 1), 'sample': order, 'group': [groups[s] for s in order]}).to_csv(
        out / 'clustering.tsv', sep='\t', index=False)
    pd.DataFrame(Z, columns=['left', 'right', 'distance', 'size']).to_csv(out / 'linkage.tsv', sep='\t', index=False,
                                                                          float_format='%.5g')
    tables = {'pairs': out / 'pairs.tsv', 'by_chrom': out / 'by_chrom.tsv', 'by_condition': out / 'by_condition.tsv', 'class_switches': out / 'class_switches.tsv',
              'correlation': out / 'correlation.tsv', 'clustering': out / 'clustering.tsv', 'linkage': out / 'linkage.tsv'}
    if window is not None:
        tables['by_window'] = out / 'by_window.tsv'
    facts = {'samples': labels, 'bins_any': int(wide.notna().any(axis=1).sum()),
             'bins_all': int(wide.notna().all(axis=1).sum()), 'method': p['method'], 'linkage': p['linkage'],
             'window': window}
    notes = condition_lines

    ref_cond = p.get('reference_condition')
    if ref_cond:
        members = [l for l in labels if groups[l] == ref_cond]
        if not members:
            raise ValueError(f'reference_condition {ref_cond!r} has no sample among the tracks (conditions: '
                             f'{sorted(set(groups.values()))})')
        rows = []
        within_unit = []
        for s in labels:
            others = [m for m in members if m != s and units[m] != units[s]]
            same = False
            if not others:      # the reference has no other unit: its other libraries of the same unit, said in the facts
                others = [m for m in members if m != s]
                same = bool(others)
                if same:
                    within_unit.append(s)
            vals = [pair_values(arr[s], arr[m]) for m in others]
            # a sample with its own registered control in the reference condition (pair_with) is also read against that
            # control alone (mainline A52): leaving out the own unit above leaves the donor difference in the mean
            own = controls.get(s, '')
            own_vals = pair_values(arr[s], arr[own]) if own in arr and groups.get(own) == ref_cond else None
            rows.append({'sample': s, 'group': groups[s], 'n_compared': len(others), 'same_unit_only': same,
                         'mean_r_to_reference': float(np.mean([v[1] for v in vals])) if vals else float('nan'),
                         'mean_switched_to_reference': float(np.mean([v[2] for v in vals])) if vals else float('nan'),
                         'own_control': own if own_vals else '',
                         'r_to_own_control': own_vals[1] if own_vals else float('nan'),
                         'switched_to_own_control': own_vals[2] if own_vals else float('nan')})
        pd.DataFrame(rows).to_csv(out / 'by_sample.tsv', sep='\t', index=False, float_format='%.10g')
        tables['by_sample'] = out / 'by_sample.tsv'
        facts['reference_condition'] = ref_cond
        facts['reference_samples'] = members
        notes.append(f'by_sample compares each sample with the {len(members)} samples of {ref_cond} one by one, leaving out '
                     'itself and samples of its own biological unit, so reference and other samples are read the same way')
        with_own = [r['sample'] for r in rows if r['own_control']]
        if with_own:
            within = {}
            for r in rows:
                if r['own_control']:
                    within.setdefault((groups[r['sample']], units[r['sample']]), []).append(r['switched_to_own_control'])
            notes.append(f'{len(with_own)} samples have their own registered control: switched_to_own_control reads each '
                         'against that control alone (no donor difference); per condition and unit (pairs of one unit '
                         'averaged): ' + ', '.join(f'{g} {u} {np.mean(v):.4f}' for (g, u), v in within.items()))
        if within_unit:
            notes.append(f'{", ".join(within_unit)}: no other biological unit in {ref_cond}, so they are compared with the other '
                         'libraries of their own unit (replicate-library agreement, same_unit_only true)')
        if len(set(groups.values())) > 1:
            cbins, switches, by_strength, single = consensus_tables(wide, groups, ref_cond)
            cbins.to_csv(out / 'consensus_bins.tsv', sep='\t', index=False, float_format='%.6g')
            switches.to_csv(out / 'consensus_switches.tsv', sep='\t', index=False, float_format='%.6g')
            by_strength.to_csv(out / 'switching_by_strength.tsv', sep='\t', index=False, float_format='%.6g')
            tables.update(consensus_bins=out / 'consensus_bins.tsv', consensus_switches=out / 'consensus_switches.tsv',
                          switching_by_strength=out / 'switching_by_strength.tsv')
            facts['consensus_single_sample_conditions'] = single
            for row in switches.to_dict('records'):
                notes.append(
                    f"{row['condition']} vs {ref_cond}, bins whose samples agree in each condition: "
                    f"{row['switched_consistent']:.4f} switched ({row['n_switched_consistent']} of {row['consistent_bins']}); "
                    f"start A retained {row['A_retained']:.4f}, to B {row['A_to_B']:.4f}, to mixed {row['A_to_mixed']:.4f}; "
                    f"start B retained {row['B_retained']:.4f}, to A {row['B_to_A']:.4f}, to mixed {row['B_to_mixed']:.4f}. "
                    f"Mixed bins (samples disagree): {row['mixed_share_reference']:.4f} of {ref_cond}, "
                    f"{row['mixed_share_condition']:.4f} of {row['condition']}; among them the condition-mean sign "
                    f"differs in {row['switched_mean_sign_weak']:.4f}")
            if single:
                notes.append(f'{", ".join(single)}: one sample, so its consensus class is that sample\'s sign (agreement '
                             'between replicates cannot be checked there)')

    if job['inputs'].get('reference'):
        ref = pd.read_csv(job['inputs']['reference'], sep='\t')
        ref['chrom'] = ref.chrom.astype(str)
        ref = ref.set_index(['chrom', 'start', 'end'])['E1'].reindex(wide.index).to_numpy(float)
        rows = []
        for label in labels:
            n, r, sw = pair_values(arr[label], ref)
            rates = switch_rates(ref, arr[label])
            rows.append({'sample': label, 'group': groups[label], 'bins': n, 'same_sign': 1 - sw if n else float('nan'),
                         'A_to_B': rates['frac_A_to_B'], 'B_to_A': rates['frac_B_to_A'], 'switched': sw,
                         'r_with_reference': r})
        pd.DataFrame(rows).to_csv(out / 'agreement.tsv', sep='\t', index=False, float_format='%.10g')
        tables['agreement'] = out / 'agreement.tsv'
        if ref_cond:
            notes.append(f'agreement.tsv reads every sample against the baseline track; the {ref_cond} samples are part of '
                         'that baseline, so their agreement is higher by construction: compare conditions on by_sample')
    facts['seconds'] = timer.seconds()
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()

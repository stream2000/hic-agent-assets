"""e1_concordance: how alike the samples' compartment tracks are, and how many bins switch A/B between them.

Inputs: tracks: [{label, path, group, unit}] E1 tables; reference (optional): a baseline track table (column E1).
Params: column, method (pearson|spearman, for the matrix and clustering), linkage (complete|average),
reference_condition (optional: the condition whose samples each sample is compared with one by one), window (optional,
bp: the per-window table).

Every pairwise number is over the bins whose E1 is finite and non-zero in both tracks (a bin with E1 exactly 0 has no
A/B sign).

Outputs:
- pairs.tsv: every unordered pair: n, Pearson r, fraction of bins whose sign differs, Spearman rho, and the median over chromosomes of the per-chromosome r and rho;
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
  |E1| (where switching concentrates). Group values, one row per condition: not sent to compare.
- axis_match.tsv (tracks carrying the leading vectors E<k>_raw beside the axis column, as compartment_eigenvector and
  compartment_baseline write them): every pair and eigenvector region (an arm of the assembly's arms table, else the
  chromosome): which leading vector each map's axis is there (the E<k>_raw whose absolute value is the axis column's
  on most of the region's bins: axis=genes and axis=gc choose per map and region), whether the two are the same, and
  over the bins valid in both the Pearson r of the two axes and their switched fraction, beside the same on E1_raw of
  both. A switch or an r between two maps compares two patterns where their axes are different vectors; the r of the
  two axes says whether two differently named vectors are one pattern (the order of eigenvectors can change between
  maps). With reference_condition, by_sample.tsv gains per sample the regions where its axis is another vector than
  that of a compared reference sample, and the r and switched fraction there on the axes and on E1 of both."""
import re
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from _hic import Timer, name_map, read_job, write_result

QUINTILES = 5
NAMED = 6                             # regions named per sample in by_sample (all in axis_match.tsv)
RAW = re.compile(r'^E(\d+)_raw$')     # the leading vectors beside the axis (compartment_eigenvector e1.tsv)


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


def bin_vectors(axis, raw):
    """Per bin, the leading vector the axis column is ('E1', 'E2', ...: where |axis| equals |E<k>_raw|; the axis is a
    signed copy of one of them, compartment_eigenvector e1.tsv), None where it has no value or is none of them."""
    out = np.full(len(axis), None, dtype=object)
    left = np.isfinite(axis) & (axis != 0)
    for name in sorted(raw, key=lambda c: int(RAW.match(c).group(1))):
        v = raw[name]
        hit = left & np.isfinite(v) & np.isclose(np.abs(axis), np.abs(v), rtol=1e-6, atol=0)
        out[hit] = name[:-len('_raw')]
        left &= ~hit
    return out


def bin_regions(chrom, start, arms_path):
    """Per bin its eigenvector region: the arm of the assembly's arms table holding the bin's start (named
    <chrom>_<arm>, as compartment_eigenvector names its view regions), the whole chromosome where the table has none."""
    names = chrom.astype(object).copy()
    if arms_path and Path(arms_path).is_file():
        arms = pd.read_csv(arms_path, sep='\t')
        mapping = name_map(arms.chrom.astype(str).unique(), list(dict.fromkeys(chrom)))
        for r in arms.itertuples(index=False):
            c = mapping.get(str(r.chrom))
            if c is not None:
                names[(chrom == c) & (start >= int(r.start)) & (start < int(r.end))] = f'{c}_{str(r.name).split("_")[-1]}'
    return names.astype(str)


def _region_r(x, y, idx, size):
    """(n, Pearson r, bins with another sign) per region index over the given bins (r with 3 bins or more)."""
    n = np.bincount(idx, minlength=size).astype(float)
    s = {k: np.bincount(idx, weights=w, minlength=size) for k, w in
         (('x', x), ('y', y), ('xx', x * x), ('yy', y * y), ('xy', x * y))}
    with np.errstate(invalid='ignore', divide='ignore'):
        cov = s['xy'] - s['x'] * s['y'] / n
        vx, vy = s['xx'] - s['x'] ** 2 / n, s['yy'] - s['y'] ** 2 / n
        r = np.where((n >= 3) & (vx > 0) & (vy > 0), cov / np.sqrt(vx * vy), np.nan)
    flips = np.bincount(idx, weights=((x > 0) != (y > 0)).astype(float), minlength=size)
    return n.astype(int), np.clip(r, -1, 1), flips.astype(int)


def axis_match(arr, raw, labels, groups, chrom, start, arms_path):
    """axis_match.tsv rows (see the module docstring), or None when fewer than two tracks carry their leading vectors.
    A map's vector in a region is the one its axis is on most of the region's bins."""
    have = [l for l in labels if raw.get(l)]
    if len(have) < 2:
        return None
    region = bin_regions(chrom, start, arms_path)
    names, idx = np.unique(region, return_inverse=True)
    size = len(names)
    lo = pd.Series(start).groupby(idx).min().reindex(range(size)).to_numpy()
    hi = pd.Series(start).groupby(idx).max().reindex(range(size)).to_numpy()
    width = int(np.median(np.diff(np.unique(start)))) if len(np.unique(start)) > 1 else 0
    chrom_of = pd.Series(chrom).groupby(idx).first().reindex(range(size)).to_numpy()
    major = {}
    for l in have:
        v = bin_vectors(arr[l], raw[l])
        kinds = sorted({x for x in v if x is not None})
        counts = np.array([np.bincount(idx[v == k], minlength=size) for k in kinds]) if kinds else np.zeros((0, size))
        major[l] = [kinds[int(np.argmax(counts[:, i]))] if len(kinds) and counts[:, i].max() > 0 else ''
                    for i in range(size)]
    rows = []
    for a, b in combinations(have, 2):
        ok = valid(arr[a], arr[b])
        n, r, flips = _region_r(arr[a][ok], arr[b][ok], idx[ok], size)
        e1a, e1b = raw[a].get('E1_raw'), raw[b].get('E1_raw')
        if e1a is not None and e1b is not None:
            okE = ok & valid(e1a, e1b)
            nE, rE, flipsE = _region_r(e1a[okE], e1b[okE], idx[okE], size)
        else:
            nE, rE, flipsE = np.zeros(size, int), np.full(size, np.nan), np.zeros(size, int)
        for i in np.flatnonzero(n):
            va, vb = major[a][i], major[b][i]
            rows.append({'sample_a': a, 'condition_a': groups[a], 'sample_b': b, 'condition_b': groups[b],
                         'region': names[i], 'chrom': chrom_of[i], 'start': int(lo[i]), 'end': int(hi[i]) + width,
                         'n': int(n[i]), 'vector_a': va, 'vector_b': vb,
                         'same_vector': (va == vb) if va and vb else None, 'pearson': r[i],
                         'n_switched': int(flips[i]), 'frac_switched': flips[i] / n[i],
                         'n_E1': int(nE[i]), 'pearson_E1': rE[i], 'n_switched_E1': int(flipsE[i]),
                         'frac_switched_E1': flipsE[i] / nE[i] if nE[i] else np.nan})
    return pd.DataFrame(rows, columns=['sample_a', 'condition_a', 'sample_b', 'condition_b', 'region', 'chrom', 'start',
                                       'end', 'n', 'vector_a', 'vector_b', 'same_vector', 'pearson', 'n_switched',
                                       'frac_switched', 'n_E1', 'pearson_E1', 'n_switched_E1', 'frac_switched_E1'])


def other_vector(match, s, others):
    """Per sample, over the (compared reference sample, region) cells of axis_match: the regions where its axis is
    another vector than the compared sample's, and the r and switched fraction there on the axes and on E1 of both;
    the switched fraction on the cells with one vector beside it."""
    cells = match[((match.sample_a == s) & match.sample_b.isin(others)) | ((match.sample_b == s) & match.sample_a.isin(others))]
    known = cells[cells.same_vector.notna()]
    diff, same = known[known.same_vector == False], known[known.same_vector == True]  # noqa: E712 (object column)
    pooled = lambda t, k, n: float(t[k].sum() / t[n].sum()) if len(t) and t[n].sum() else np.nan
    median = lambda x: float(np.nanmedian(x)) if len(x) and np.isfinite(x).any() else np.nan
    shown = diff.drop_duplicates('region')
    mine = lambda x, own: x.vector_a if (x.sample_a == s) == own else x.vector_b
    names = ', '.join(f'{x.region} {mine(x, True)} against {mine(x, False)}' for x in shown.head(NAMED).itertuples())
    return {'regions_compared': int(known.region.nunique()), 'regions_other_vector': int(diff.region.nunique()),
            'regions_other_vector_names': (f'{s}: {names}' + (f', +{len(shown) - NAMED} more' if len(shown) > NAMED else '')
                                           if len(shown) else ''),
            'r_other_vector': median(diff.pearson.to_numpy(float)),
            'switched_other_vector': pooled(diff, 'n_switched', 'n'),
            'r_other_vector_E1': median(diff.pearson_E1.to_numpy(float)),
            'switched_other_vector_E1': pooled(diff, 'n_switched_E1', 'n_E1'),
            'switched_same_vector': pooled(same, 'n_switched', 'n')}, diff


def _vector_note(s, row, diff, ref_cond):
    shown = diff.drop_duplicates('region')
    named = ', '.join(f"{x.region} ({x.vector_a if x.sample_a == s else x.vector_b} against "
                      f"{x.vector_b if x.sample_a == s else x.vector_a})" for x in shown.head(8).itertuples())
    rng = diff.pearson.dropna()
    return (f"{s}: in {row['regions_other_vector']} of {row['regions_compared']} regions its axis is another leading "
            f"vector than that of a compared {ref_cond} sample ({named}" + (f"; +{len(shown) - 8} more" if len(shown) > 8 else '')
            + f"): r of the two axes there median {row['r_other_vector']:.3f}"
            + (f" ({rng.min():.3f} to {rng.max():.3f})" if len(rng) > 1 else '')
            + f", switched {row['switched_other_vector']:.4f}; the same bins with E1 on both r "
            f"{row['r_other_vector_E1']:.3f}, switched {row['switched_other_vector_E1']:.4f}; the regions with one vector "
            f"switched {row['switched_same_vector']:.4f} (axis_match.tsv)")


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
    if not isinstance(items, list):
        # a dict {sample: path} reaches the job as a dict, with no condition or unit per sample
        raise ValueError('tracks takes the compartment_eigenvector result of the samples (pass the result itself, '
                         'tracks=<the compartment_eigenvector result>: it carries each sample\'s condition and unit); '
                         f'got a {type(items).__name__}'
                         + (f' of {len(items)} entries ({{sample: path}} carries no condition)' if isinstance(items, dict)
                            else ''))
    groups = {it['label']: it.get('group', '') for it in items}
    units = {it['label']: it.get('unit') or it['label'] for it in items}
    controls = {it['label']: it.get('pair_with') or '' for it in items}
    frames, raw_frames = [], {}
    for item in items:
        # the leading vectors beside the axis, when the track carries them: which vector the axis is per region
        raw_cols = [c for c in pd.read_csv(item['path'], sep='\t', nrows=0).columns if RAW.match(c)]
        t = pd.read_csv(item['path'], sep='\t', usecols=list(dict.fromkeys(['chrom', 'start', 'end', col, *raw_cols])))
        t['chrom'] = t.chrom.astype(str)
        t = t.set_index(['chrom', 'start', 'end'])
        frames.append(t[col].rename(item['label']))
        raw_frames[item['label']] = t[raw_cols]
    wide = pd.concat(frames, axis=1)
    labels = list(wide.columns)
    arr = {l: wide[l].to_numpy(float) for l in labels}
    raw = {l: {c: f[c].reindex(wide.index).to_numpy(float) for c in f.columns} for l, f in raw_frames.items()}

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
    match = axis_match(arr, raw, labels, groups, chrom, wide.index.get_level_values('start').to_numpy(np.int64),
                       (job.get('references') or {}).get('arms'))
    if match is not None:
        match.to_csv(out / 'axis_match.tsv', sep='\t', index=False, float_format='%.6g')
        tables['axis_match'] = out / 'axis_match.tsv'
        known = match[match.same_vector.notna()]
        facts['axis_match'] = {'pair_regions': int(len(known)), 'pair_regions_other_vector': int((known.same_vector == False).sum()),  # noqa: E712
                               'tracks_without_vectors': [l for l in labels if not raw.get(l)]}
        if not p.get('reference_condition') and (known.same_vector == False).any():  # noqa: E712
            notes.append(f"{facts['axis_match']['pair_regions_other_vector']} of {len(known)} pair and region cells have "
                         'axes that are different leading vectors in the two maps (axis_match.tsv: the two vectors, the r '
                         'of the two axes, the switched fraction on them and on E1 of both)')
    else:
        facts['axis_match'] = {'why_not': 'fewer than two tracks carry their leading vectors (E1_raw, E2_raw, ...)'}

    ref_cond = p.get('reference_condition')
    if ref_cond:
        members = [l for l in labels if groups[l] == ref_cond]
        if not members:
            raise ValueError(f'reference_condition {ref_cond!r} has no sample among the tracks (conditions: '
                             f'{sorted(set(groups.values()))})')
        rows = []
        within_unit, vector_notes = [], []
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
            row = {'sample': s, 'group': groups[s], 'n_compared': len(others), 'same_unit_only': same,
                   'mean_r_to_reference': float(np.mean([v[1] for v in vals])) if vals else float('nan'),
                   'mean_switched_to_reference': float(np.mean([v[2] for v in vals])) if vals else float('nan'),
                   'own_control': own if own_vals else '',
                   'r_to_own_control': own_vals[1] if own_vals else float('nan'),
                   'switched_to_own_control': own_vals[2] if own_vals else float('nan')}
            if match is not None and raw.get(s):
                vec, diff = other_vector(match, s, others)
                row.update(vec)
                if vec['regions_other_vector']:
                    vector_notes.append(_vector_note(s, vec, diff, ref_cond))
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / 'by_sample.tsv', sep='\t', index=False, float_format='%.10g')
        tables['by_sample'] = out / 'by_sample.tsv'
        notes += vector_notes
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

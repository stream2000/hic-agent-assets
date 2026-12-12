"""e1_concordance: how alike the samples' compartment tracks are, and how many bins switch A/B between them.

Inputs: tracks: [{label, path, group, unit}] E1 tables; reference (optional): a baseline track table (column E1).
Params: column, method (pearson|spearman, for the matrix and clustering), linkage (complete|average),
reference_condition (optional: the condition whose samples each sample is compared with one by one), window (optional,
bp: the per-window table), stratum_field (resolved by hicrun: each track item then carries its `stratum`).

Every pairwise number is over the bins whose E1 is finite and non-zero in both tracks (a bin with E1 exactly 0 has no
A/B sign).

Outputs:
- pairs.tsv: every unordered pair: n, Pearson r, fraction of bins whose sign differs, Spearman rho, and the median over chromosomes of the per-chromosome r and rho;
  with samples in two or more registered strata (stratum_field: cohort, batch or series), each pair's two strata and
  whether they are one (a pair across strata differs by its stratum as well, as two restriction enzymes or cohorts);
- by_chrom.tsv: every pair and chromosome: n, Pearson r, Spearman rho (scipy spearmanr), switched fraction;
- by_window.tsv (window set, in bp): every pair, chromosome and window of `window` bp along it (bins by start, from
  0): n, Pearson r and switched fraction over the bins valid in both (r with 3 bins or more), where one stretch of a
  chromosome changed and the whole-chromosome r averages it with the rest;
- by_condition.tsv: one row per sample and condition: the median (min, max, n) Pearson r of the sample's E1 with that
  condition's samples, itself and its own unit left out (how alike a sample is to each condition, and within its own);
- class_switches.tsv: every ordered pair (from, to): bins A in `from` that are B in `to`, and B to A;
- correlation.tsv and clustering.tsv: the sample x sample matrix (`method`) and the leaf order of hierarchical clustering
  on 1 - r (`linkage`);
- by_sample.tsv: per sample, the mean r, mean switched fraction and mean direction ((A->B - B->A) / bins, A and B on
  the reference sample) against the samples of `reference_condition`,
  leaving out the sample itself and every sample of the same biological unit (so a reference sample is not compared
  with itself or its own replicate library), and n_compared (n_other_stratum of them in another registered stratum); when the reference condition has a single unit, its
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
  bins (mixed in either condition) and over every bin (the plain mean-sign reading), and by starting class (bins
  whose reference-condition mean is A that have a B condition mean, and B to A: every bin counts, so this reading
  does not shrink with the number of samples as the replicate-consistent one does); the large changes beside it (the
  same switches with |delta E1| over (P85 - P15) / 2 of the reference mean, per chromosome: large_switches); and the
  share of mixed bins in each condition, the noise floor of a replicate-consistent switch;
  switching_by_strength.tsv: the condition-mean-sign switched fraction by quintile of the reference condition's mean
  |E1| (where switching concentrates). Group values, one row per condition: not sent to compare;
  label_exchange.tsv (two or more units with samples in both conditions): per other condition, the
  condition-mean switched share and direction ((A->B - B->A) / bins, A and B on the reference mean) against the same
  with the condition labels exchanged within units (every sample of a unit changes side; samples of a unit in one
  condition only keep theirs): every labeling up to EXCHANGE_EXACT_UNITS units, else EXCHANGE_DRAWS random ones; the
  null median, the one-sided p of the share (at least the observed) and the two-sided p of the direction, the
  identity labeling counted, and the smallest p these labelings allow (each the p of the most extreme labeling: when
  every sample is in an exchanged unit, exchanging all of them swaps the sides and leaves the share, so only half the
  labelings differ and the smallest p is 2 / 2^k; labelings_distinct). It asks whether the condition means differ more than under exchanged labels; the
  per-sample criterion (by_sample against the reference samples) asks whether each sample exceeds the reference
  samples' own differences: on the same data the two can give different evidence.
- axis_match.tsv (tracks carrying the leading vectors E<k>_raw beside the axis column, as compartment_eigenvector and
  compartment_baseline write them, with their region column): every pair and eigenvector region (the view region the
  maps were decomposed in, e1.tsv region: an arm or the whole chromosome; maps decomposed in different regions are
  refused), the signed Pearson r of each leading vector of one map with each of the other (r_E<i>_E<j>), which leading
  vector each map's axis is there (the E<k>_raw whose absolute value is the axis column's on most of the region's
  bins), and over the bins valid in both the Pearson r of the two axes and their switched fraction. Where the two axes' r^2 is under
  SHARED_R2 while one axis and a differently numbered vector of the other map have an r^2 over it (either way: a's axis
  against b's other vectors, b's axis against a's), the two maps' axes are different structures there
  (other_structure, other_structure_by says which way): the order of eigenvectors can change between maps, so the axis
  of one is another numbered vector of the other. Those bins are left out of every reading of the pair (pairs.tsv
  bins_left_out, by_chrom, by_window, class_switches, the correlation matrix, by_sample) and, with
  reference_condition, of the comparison of the two conditions: every sample of the condition is empty there for the
  consensus, the label exchange, the scoped switching and the split halves (consensus_switches bins_left_out and
  regions_left_out: the union over the condition's maps and the reference maps); by_sample names them per sample
  (regions_other_structure), a validity problem.
- kappa (pairs.tsv, by_sample kappa_to_reference): Cohen's kappa of the two maps' A/B labels, the agreement of their
  signs beyond what their A shares give by chance (1 the same labels, 0 chance). A sample whose genome E1 r with the
  reference samples is at most R_SHARED (by_sample mean_r_to_reference) shares under 16 % of its variance with them: a
  validity problem, its bin-by-bin switches against them are not read. With halves, by_sample own_segregation says
  which state the map is in (own_segregation): no reproducible segregation on its own E1 (the chromosome-block
  interval of its held-out strength holds 1), a pattern of its own unlike the reference (the r gate holds and the
  interval does not hold 1), following the reference (no gate), or cannot be judged (a held-out strength with no
  interval: fewer than three chromosomes). by_sample_parts reads each other part (a sex chromosome, a phased copy) the
  same way on its own bins and its own held-out strength (compartment_split_half parts.tsv): one gate, one state
  rule, the part never pooled with the autosomes.
- by_sample within_unit / r_within_unit: each library's other libraries of the same biological unit, named with their
  E1 r (the spread between libraries of one unit, the ruler a difference between units is read against).
- split_switching.tsv (halves: compartment_split_half results): per pair across conditions (with reference_condition
  each sample against the reference samples, of its stratum when the samples carry strata), the bins whose sign
  differs on half 1 and on half 2, and those that switch the same way on both halves against the count chance gives two
  halves that switch independently within the reference class (per direction, n x p1 x p2 over the bins of that class
  on both reference halves, per chromosome: A->B on both nA x pB1 x pB2 among the nA bins A on both, B->A alike), their
  ratio with its chromosome-block interval; a pair whose interval reaches 1 is at chance, a validity problem (by_sample
  split_pairs_at_chance); under three chromosomes there is no interval and no call (split_pairs_no_call).
- heldout_change.tsv (split_chroms: compartment_split_half results bound to by_chrom; with reference_condition): per
  condition the mean log2 held-out strength of its maps minus the reference maps', on the chromosomes common to every
  map, with its chromosome-block interval (the chromosomes drawn together for every map): the held-out direction on its
  own evidence where a side has one unit (a query reads it when own E1 and held-out corners give opposite signs).
- scoped_switching.tsv and by_interval.tsv (regions: a BED of intervals, and/or min_delta: |delta E1| at least it; with
  reference_condition): the condition-mean switching and its direction in the intervals, outside them and over the
  genome, among every bin or the bins whose condition-mean E1 moved by at least min_delta (delta = condition mean minus
  reference mean), with a chromosome-block interval of the direction; per interval its counts and mean delta."""
import re
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from _corner import GENOME_SUMS, heldout_strength, interval_holds_one
from _hic import Timer, align_chroms, align_track, chromosome_parts, name_map, read_job, write_result
from _stats import BLOCK_FEWEST, block_interval, interval_columns

QUINTILES = 5
EXCHANGE_EXACT_UNITS = 12             # up to 4096 labelings enumerated; more units take random labelings
EXCHANGE_DRAWS = 4095
EXCHANGE_CHUNK = 128
NAMED = 6                             # regions named per sample in by_sample (all in axis_match.tsv)
# two maps' axes in a region are different structures when their r^2 is under one half while one of them and a
# differently numbered leading vector of the other map have an r^2 over one half: a map's leading vectors are
# orthogonal, so at most one of them can share more than half its variance with a given track (near enough under
# Pearson, the vectors not being exactly centred), and no cutoff is tuned on data
SHARED_R2 = 0.5
RAW = re.compile(r'^E(\d+)_raw$')     # the leading vectors beside the axis (compartment_eigenvector e1.tsv)
# a sample whose genome E1 r with the reference samples is at most this shares under 16 % of its variance with them
# (r^2 0.16): its bin-by-bin sign differences are not read as switches. Provisional: it sits in the gap between the
# samples whose pattern is gone (r up to 0.29) and every other sample (from 0.52) of the development maps, read per arm
R_SHARED = 0.40


def consensus(values):
    """Per bin: 'A' / 'B' when every column is > 0 / < 0, 'mixed' when they disagree, 'missing' when one is not finite
    or exactly 0 (no sign)."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v).all(axis=1) & (v != 0).all(axis=1)
    pos, neg = (v > 0).all(axis=1), (v < 0).all(axis=1)
    return np.where(~ok, 'missing', np.where(pos, 'A', np.where(neg, 'B', 'mixed')))


def net_direction(ref, switched, eligible, chrom):
    """Chromosome totals and interval of (A->B - B->A) / eligible bins."""
    names, block = np.unique(chrom[eligible], return_inverse=True)
    starts = ref[eligible]
    flips = switched[eligible]
    ab = np.bincount(block[flips & (starts > 0)], minlength=len(names))
    ba = np.bincount(block[flips & (starts < 0)], minlength=len(names))
    totals = np.bincount(block, minlength=len(names))
    n_switch_chroms = int(np.count_nonzero(ab + ba))
    interval = block_interval(np.column_stack((ab - ba, totals)), lambda t: t[:, 0] / t[:, 1]) \
        if n_switch_chroms >= BLOCK_FEWEST else {}
    return names, ab, ba, n_switch_chroms, interval


def switch_direction(ref, switched, eligible, chrom, prefix):
    names, ab, ba, n_switch_chroms, ci = net_direction(ref, switched, eligible, chrom)
    return {f'n_{prefix}_A_to_B': int(ab.sum()), f'n_{prefix}_B_to_A': int(ba.sum()),
            f'{prefix}_by_chrom': '; '.join(f'{c} {a}:{b}' for c, a, b in zip(names, ab, ba) if a or b),
            f'{prefix}_direction_low': ci.get('low'), f'{prefix}_direction_high': ci.get('high'),
            f'{prefix}_switch_chroms': n_switch_chroms, f'{prefix}_eligible_chroms': len(names)}


def large_switches(ref, con, ms, flip, chrom):
    """The large-change reading beside the condition-mean sign (consensus_switches): the switches whose |delta E1| is
    over t = (P85 - P15) / 2 of the reference mean over the bins compared (Haarhuis et al. 2017's data-relative cut),
    with t in E1 units and as multiples of the sd of the reference mean and of delta (t is invariant only to a positive
    scale shared by both tracks, no general unit), and the counts per chromosome."""
    if ms.sum() < 2:
        return {'threshold_large': np.nan, **switch_direction(ref, np.zeros_like(flip), np.zeros_like(ms), chrom, 'large')}
    x, d = ref[ms], (con - ref)[ms]
    p15, p85 = np.percentile(x, [15, 85])
    t = (p85 - p15) / 2
    eligible = ms & (np.abs(con - ref) > t)
    return {'threshold_large': float(t), 'threshold_large_sd_reference': float(t / x.std()) if x.std() else np.nan,
            'threshold_large_sd_delta': float(t / d.std()) if d.std() else np.nan,
            **switch_direction(ref, flip, eligible, chrom, 'large')}


def condition_mean(wide, members):
    tracks = wide[members]
    return tracks.where(tracks != 0).mean(axis=1, skipna=False).to_numpy(float)


def consensus_tables(wide, groups, ref_cond):
    """(bins, switches, by_strength, single) for every condition against ref_cond (see the module docstring)."""
    conds = sorted(set(groups.values()), key=lambda c: (c != ref_cond, c))
    chrom = wide.index.get_level_values('chrom').to_numpy(str)
    members = {c: [l for l in wide.columns if groups[l] == c] for c in conds}
    cls = {c: consensus(wide[members[c]].to_numpy(float)) for c in conds}
    mean = {c: condition_mean(wide, members[c]) for c in conds}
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
        # the same switch by starting class on the condition means: every bin with a mean in both counts, none is set
        # aside because one sample disagrees, so it does not shrink with the number of samples (it carries the sign
        # noise of bins near 0 instead: switching_by_strength)
        for start, other, side in (('A', 'B', mean[ref_cond] > 0), ('B', 'A', mean[ref_cond] < 0)):
            n = int((ms & side).sum())
            go = int((ms & side & flip).sum())
            row.update({f'n_mean_{start}': n,
                        f'mean_{start}_to_{other}': go / n if n else np.nan})
        row.update(switch_direction(mean[ref_cond], flip, ms, chrom, 'mean'))
        row.update(large_switches(mean[ref_cond], mean[c], ms, flip, chrom))
        row.update({'consistent_bins': int(consistent.sum()), 'n_switched_consistent': int(switched.sum()),
                    'switched_consistent': switched.sum() / consistent.sum() if consistent.sum() else np.nan,
                    'weak_bins': int(weak.sum()),
                    'switched_mean_sign_weak': (flip & weak).sum() / weak.sum() if weak.sum() else np.nan,
                    'switched_mean_sign_all': flip.sum() / ms.sum() if ms.sum() else np.nan,
                    'mixed_share_reference': float((r == 'mixed').sum() / (r != 'missing').sum()) if (r != 'missing').any() else np.nan,
                    'mixed_share_condition': float((k == 'mixed').sum() / np.isin(k, ['A', 'B', 'mixed']).sum())
                    if np.isin(k, ['A', 'B', 'mixed']).any() else np.nan})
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


def _raw_names(raw):
    return sorted(raw, key=lambda c: int(RAW.match(c).group(1)))


def bin_regions(have, regions_of):
    """Per bin the view region the maps were decomposed in (e1.tsv region; empty where no map has a value); maps
    decomposed in different regions (one per arm, one whole) are refused: their vectors are not read on one region."""
    region = np.full(len(regions_of[have[0]]), None, dtype=object)
    for l in have:
        mine = regions_of[l]
        known = ~pd.isna(mine)
        clash = known & ~pd.isna(region) & (region != mine)
        if clash.any():
            i = int(np.flatnonzero(clash)[0])
            raise ValueError(f'the tracks were decomposed in different regions ({have[0]} {region[i]}, {l} {mine[i]}): '
                             'compute every map with one view')
        region = np.where(known, mine, region)
    return region


def axis_match(arr, raw, labels, groups, chrom, start, regions_of):
    """Axis comparison rows, pairwise exclusion masks and region label per bin. Returns empty results when fewer
    than two tracks carry their leading vectors and their regions. A map's
    vector in a region is the one its axis is on most of the region's bins, and every region gives the signed Pearson r
    of each leading vector of one map with each of the other (r_E<i>_E<j>: map a's E<i>_raw against map b's E<j>_raw,
    as written)."""
    have = [l for l in labels if raw.get(l) and l in regions_of]
    if len(have) < 2:
        return None, {}, None
    width = int(np.median(np.diff(np.unique(start)))) if len(np.unique(start)) > 1 else 0
    vectors = {l: bin_vectors(arr[l], raw[l]) for l in have}
    region = bin_regions(have, regions_of)
    region = np.where(pd.isna(region), '', region).astype(str)
    names, idx = np.unique(region, return_inverse=True)
    size = len(names)
    lo = pd.Series(start).groupby(idx).min().reindex(range(size)).to_numpy()
    hi = pd.Series(start).groupby(idx).max().reindex(range(size)).to_numpy()
    chrom_of = pd.Series(chrom).groupby(idx).first().reindex(range(size)).to_numpy()
    rows, rcols, masks = [], [], {}
    for a, b in combinations(have, 2):
        major = {}
        for l in (a, b):
            v = vectors[l]
            kinds = sorted({x for x in v if x is not None})
            counts = np.array([np.bincount(idx[v == k], minlength=size) for k in kinds]) if kinds else np.zeros((0, size))
            major[l] = [kinds[int(np.argmax(counts[:, i]))] if len(kinds) and counts[:, i].max() > 0 else ''
                        for i in range(size)]
        ok = valid(arr[a], arr[b]) & (region != '')
        n, r, flips = _region_r(arr[a][ok], arr[b][ok], idx[ok], size)
        table = {}
        for ka in _raw_names(raw[a]):
            for kb in _raw_names(raw[b]):
                x, y = raw[a][ka], raw[b][kb]
                okk = valid(x, y)
                col = f'r_{ka[:-len("_raw")]}_{kb[:-len("_raw")]}'
                table[col] = _region_r(x[okk], y[okk], idx[okk], size)[1]
                if col not in rcols:
                    rcols.append(col)
        flagged = []
        for i in np.flatnonzero(n):
            va, vb = major[a][i], major[b][i]
            flag, by = other_structure(va, vb, r[i], {c: v[i] for c, v in table.items()}, a, b)
            if flag:
                flagged.append(names[i])
            rows.append({'sample_a': a, 'condition_a': groups[a], 'sample_b': b, 'condition_b': groups[b],
                         'region': names[i], 'chrom': chrom_of[i], 'start': int(lo[i]), 'end': int(hi[i]) + width,
                         'n': int(n[i]), 'vector_a': va, 'vector_b': vb, 'pearson': r[i],
                         'n_switched': int(flips[i]), 'frac_switched': flips[i] / n[i],
                         **{c: v[i] for c, v in table.items()}, 'other_structure': flag,
                         'other_structure_by': by})
        if flagged:
            masks[(a, b)] = masks[(b, a)] = np.isin(region, flagged)
    return pd.DataFrame(rows, columns=['sample_a', 'condition_a', 'sample_b', 'condition_b', 'region', 'chrom', 'start',
                                       'end', 'n', 'vector_a', 'vector_b', 'pearson', 'n_switched', 'frac_switched',
                                       *rcols, 'other_structure', 'other_structure_by']), masks, region


def other_structure(va, vb, r_axes, rtab, a, b):
    """(flag, how) of one pair and region: whether the two axes are different structures there (their r^2 under
    SHARED_R2 while one axis and a differently numbered leading vector of the other map have an r^2 over it), read both
    ways: a's axis against each other vector of b, and b's axis against each other vector of a. None where a map's
    axis vector or the axes' r is unknown."""
    if not va or not vb or not np.isfinite(r_axes):
        return None, ''
    if r_axes ** 2 >= SHARED_R2:
        return False, ''
    said = []
    for key, value in rtab.items():
        ka, kb = key.split('_')[1:]
        if not np.isfinite(value) or value ** 2 <= SHARED_R2:
            continue
        if ka == va and kb != vb:
            said.append(f"{a}'s axis {va} follows {b}'s {kb} (r {value:+.2f})")
        elif kb == vb and ka != va:
            said.append(f"{b}'s axis {vb} follows {a}'s {ka} (r {value:+.2f})")
    if not said:
        return False, ''
    return True, f'axes {va} and {vb} r {r_axes:+.2f}; ' + '; '.join(said)


def structure_cells(match, s, others):
    """Per sample, over the (compared reference sample, region) cells of axis_match: the regions compared, those where
    the two axes are different structures (other_structure), named with how, and the bins left out for them."""
    cells = match[((match.sample_a == s) & match.sample_b.isin(others)) | ((match.sample_b == s) & match.sample_a.isin(others))]
    known = cells[cells.other_structure.notna()]
    flagged = known[known.other_structure == True]  # noqa: E712 (object column)
    shown = flagged.drop_duplicates('region')
    other = lambda x: x.sample_b if x.sample_a == s else x.sample_a
    names = '; '.join(f'{x.region} against {other(x)}: {x.other_structure_by}' for x in shown.head(NAMED).itertuples())
    return {'regions_compared': int(known.region.nunique()), 'regions_other_structure': int(flagged.region.nunique()),
            'regions_other_structure_names': (f'{s}: {names}' + (f'; +{len(shown) - NAMED} more' if len(shown) > NAMED
                                                                    else '') if len(shown) else ''),
            'bins_other_structure': int(flagged.n.sum())}


def valid(a, b):
    return np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)


def pair_values(a, b):
    ok = valid(a, b)
    x, y = a[ok], b[ok]
    r = float(np.corrcoef(x, y)[0, 1]) if ok.sum() > 2 else float('nan')
    return int(ok.sum()), r, float(((x > 0) != (y > 0)).mean()) if ok.sum() else float('nan')


def kappa(a, b):
    """Cohen's kappa of the A/B labels (sign) of two tracks over the bins valid in both: (agreement - chance) / (1 -
    chance), chance from each track's A share (Cohen 1960)."""
    ok = valid(a, b)
    if ok.sum() < 3:
        return float('nan')
    fa, fb = a[ok] > 0, b[ok] > 0
    po = float((fa == fb).mean())
    pa, pb = float(fa.mean()), float(fb.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def unit_libraries(pairs):
    """{sample: [(other library of its unit, genome r, median per-chromosome r, switched fraction)]} over the pairs of
    one biological unit and one condition (pairs.tsv same_unit; a unit spanning conditions, as a donor, is a paired
    design, not libraries of one sample), and the note naming each pair."""
    out, said = {}, []
    for x in pairs[pairs.same_unit & (pairs.condition_a == pairs.condition_b)].itertuples(index=False):
        out.setdefault(x.sample_a, []).append((x.sample_b, x.pearson, x.median_chrom_pearson, x.frac_switched))
        out.setdefault(x.sample_b, []).append((x.sample_a, x.pearson, x.median_chrom_pearson, x.frac_switched))
        said.append(f'{x.sample_a} vs {x.sample_b}: r {x.pearson:.3f} (per chromosome, median {x.median_chrom_pearson:.3f}), '
                    f'another sign in {x.frac_switched:.1%} of bins')
    return out, (['Libraries of one biological unit (the spread between them is the ruler for a difference between '
                  'units): ' + '; '.join(said) + '.'] if said else [])


def read_halves(items, chroms):
    """{label: DataFrame chrom/start/end/E1_half1/E1_half2 indexed by bin} of compartment_split_half results: each item's
    bound halves table."""
    if isinstance(items, dict):
        items = [{'label': k, 'path': v} for k, v in items.items()]
    out = {}
    for it in items or []:
        t = pd.read_csv(it['path'], sep='\t', usecols=['chrom', 'start', 'end', 'E1_half1', 'E1_half2'])
        t = align_chroms(t, chroms, (it['label'], 'tracks'))
        out[it['label']] = t.set_index(['chrom', 'start', 'end'])
    return out


def four_halves(ref, cond):
    """The four half values of two maps (reference halves first) on the bins where all four are finite and non-zero."""
    both = ref.join(cond, how='inner', lsuffix='_r', rsuffix='_c')[['E1_half1_r', 'E1_half2_r', 'E1_half1_c', 'E1_half2_c']]
    v = both.to_numpy(float)
    return both[np.isfinite(v).all(axis=1) & (v != 0).all(axis=1)]


def read_heldout(items):
    """{sample: {part: (H, low, high)}} from the explicitly bound split parts tables (compartment_split_half
    parts.tsv: the main part first, then each sex chromosome or phased copy)."""
    if isinstance(items, dict):
        items = [{'label': k, 'path': v} for k, v in items.items()]
    columns = ['part', 'heldout_strength', 'heldout_low', 'heldout_high']
    return {it['label']: {r[0]: tuple(r[1:]) for r in pd.read_csv(it['path'], sep='\t', usecols=columns)
                          .itertuples(index=False, name=None)} for it in items or []}


CORNERS = [f'{key}_{direction}' for direction in ('1to2', '2to1') for key in GENOME_SUMS]


def heldout_change(items, ref_cond):
    """heldout_change.tsv rows from the bound split by_chrom tables (compartment_split_half by_chrom.tsv: each map's
    corner sums and counts per chromosome under the genome group boundaries, both directions): per condition other than
    the reference, the mean log2 held-out strength of its maps minus that of the reference maps, with its
    chromosome-block interval (_stats.block_interval), the chromosomes common to every map of the two drawn together. A
    chromosome counts on the main part with every corner count above 0 and every sum given. The held-out direction on
    its own evidence, read where a strength change on own E1 and on held-out corners have opposite signs and a side has
    one unit."""
    if isinstance(items, dict):
        items = [{'label': k, 'path': v} for k, v in items.items()]
    counts, sums = CORNERS[1::2], CORNERS[::2]
    corners, group = {}, {}
    for it in items or []:
        t = pd.read_csv(it['path'], sep='\t', dtype={'chrom': str})
        main = t.primary_part.astype(str).str.lower().eq('true')
        ok = main & (t[counts].fillna(0) != 0).all(axis=1) & np.isfinite(t[sums].to_numpy(float)).all(axis=1)
        corners[it['label']] = t[ok].set_index('chrom')[CORNERS]
        group[it['label']] = it.get('group', '')
    rows = []
    reference = [m for m in corners if group[m] == ref_cond]
    for c in sorted({g for g in group.values() if g != ref_cond}):
        condition = [m for m in corners if group[m] == c]
        if not reference or not condition:
            continue
        maps = reference + condition
        names = sorted(set.intersection(*(set(corners[m].index) for m in maps)))
        k = len(CORNERS)
        S = np.hstack([corners[m].loc[names].to_numpy(float) for m in maps]) if names else np.zeros((0, k * len(maps)))

        def change(totals):
            h = np.array([[heldout_strength(list(t[j * k:(j + 1) * k])) for j in range(len(maps))] for t in totals])
            with np.errstate(invalid='ignore', divide='ignore'):
                logs = np.where(h > 0, np.log2(np.where(h > 0, h, 1.0)), np.nan)
            return logs[:, len(reference):].mean(axis=1) - logs[:, :len(reference)].mean(axis=1)

        rows.append({'condition': c, 'reference_condition': ref_cond, 'maps_condition': len(condition),
                     'maps_reference': len(reference), **interval_columns('heldout_change', block_interval(S, change))})
    return rows


def own_segregation(shares_little, held, low, high):
    """The state of a map or of one part of it (one function for the switching gate and the strength readings): 'no
    reproducible segregation' when the chromosome-block interval of its held-out strength holds 1; 'cannot be judged'
    when it has a held-out strength but no interval (fewer than three chromosomes); else 'a pattern of its own' when its
    E1 shares too little with the reference (gated); 'unlike the reference' when gated with no halves; else 'follows
    the reference'."""
    at_one = interval_holds_one(low, high)
    if at_one:
        return 'no reproducible segregation'
    if at_one is None and held is not None and np.isfinite(held):
        return 'cannot be judged (no interval: fewer than three chromosomes)'
    if shares_little:
        return 'a pattern of its own' if at_one is False else 'unlike the reference'
    return 'follows the reference'


def gated(r_to_reference):
    """Whether E1 shares too little with the reference samples to read sign differences as switches (r <= R_SHARED)."""
    return bool(np.isfinite(r_to_reference) and r_to_reference <= R_SHARED)


def split_pair(ref, cond):
    """Switching between two maps read on their split halves (ref, cond: frames with E1_half1/E1_half2), over the bins
    whose four half values are finite and non-zero: per half the share whose sign differs; the bins switched the same
    way on both halves against the count two condition halves switching independently give within each reference
    class, per chromosome: a same-way switch needs one class on both reference halves, so per direction n x p1 x p2
    over those bins of the chromosome (A->B: the nA bins A on both reference halves, p1 and p2 the shares of them B on
    each condition half; B->A alike). Marginal shares over every bin would set chance too low by about the class share
    when the reference is stable (a map of random signs reads twice chance). The ratio of the two counts with its
    chromosome-block interval (bins of one chromosome are not independent): at chance when its low end is at most 1,
    no call (None) under three chromosomes. Each map's own sign disagreement between its halves."""
    both = four_halves(ref, cond)
    if not len(both):
        return None
    r1, r2, c1, c2 = (both.to_numpy(float) > 0).T
    chrom = both.index.get_level_values('chrom').to_numpy(str)
    ab1, ab2, ba1, ba2 = r1 & ~c1, r2 & ~c2, ~r1 & c1, ~r2 & c2
    same = (ab1 & ab2) | (ba1 & ba2)
    in_a, in_b = r1 & r2, ~r1 & ~r2                  # the reference class on both halves
    names = list(dict.fromkeys(chrom))
    per = []
    for c in names:
        m = chrom == c
        na, nb = (in_a & m).sum(), (in_b & m).sum()
        per.append([(same & m).sum(), (in_a & m & ~c1).sum() * (in_a & m & ~c2).sum() / na if na else 0.,
                    (in_b & m & c1).sum() * (in_b & m & c2).sum() / nb if nb else 0.])
    per = np.array(per, float)
    exp_ab, exp_ba = per[:, 1].sum(), per[:, 2].sum()
    expected = exp_ab + exp_ba
    ratio = block_interval(np.column_stack([per[:, 0], per[:, 1] + per[:, 2]]), lambda s: s[:, 0] / s[:, 1],
                           blocks=names)
    return {'bins': len(both), 'switched_half1': float((ab1 | ba1).mean()), 'switched_half2': float((ab2 | ba2).mean()),
            'n_reference_A': int(in_a.sum()), 'n_reference_B': int(in_b.sum()),
            'n_same_way': int(same.sum()), 'expected_same_way': float(expected),
            'same_way_over_chance': float(same.sum() / expected) if expected else float('nan'),
            'over_chance_low': ratio['low'], 'over_chance_high': ratio['high'], 'n_chroms': ratio['n_blocks'],
            'n_A_to_B_both': int((ab1 & ab2).sum()), 'expected_A_to_B_both': float(exp_ab),
            'n_B_to_A_both': int((ba1 & ba2).sum()), 'expected_B_to_A_both': float(exp_ba),
            # no switch on either half is no noise call; under three chromosomes no interval, no call
            'at_chance': (False if not expected else None if ratio['low'] is None else bool(ratio['low'] <= 1)),
            'disagreement_reference': float((r1 != r2).mean()), 'disagreement_condition': float((c1 != c2).mean())}


def split_line(row):
    """One on_these_data sentence of a split pair."""
    return (f"{row['sample_condition']} vs {row['sample_reference']} on split halves: {row['n_same_way']:,} of "
            f"{row['bins']:,} bins switch the same way on both halves (A->B {row['n_A_to_B_both']:,}, B->A "
            f"{row['n_B_to_A_both']:,}) against {row['expected_same_way']:,.0f} by chance (two halves switching "
            f"independently within the reference class, n x p1 x p2 per direction: A->B {row['expected_A_to_B_both']:,.0f} "
            f"of {row['n_reference_A']:,} bins A on both reference halves, B->A {row['expected_B_to_A_both']:,.0f} of "
            f"{row['n_reference_B']:,}; switched on each half {row['switched_half1']:.1%}, {row['switched_half2']:.1%}), "
            + ('no bin switches on both halves' if not row['expected_same_way'] else
               f"{row['same_way_over_chance']:.2f} times chance on {row['n_chroms']} chromosomes, too few for a "
               'chromosome-block interval: whether it is above chance cannot be told'
               if row['at_chance'] is None else
               f"{row['same_way_over_chance']:.2f} times chance [{row['over_chance_low']:.2f}, "
               f"{row['over_chance_high']:.2f}] (chromosome blocks), "
               + ("an interval reaching 1: at the chance level, these switches are the maps' own sign noise"
                  if row['at_chance'] else 'above chance: needed for a switch, not enough (bins near E1 0 are noisy '
                                           'on both halves together)'))
            + f"; own sign disagreement between halves {row['sample_reference']} {row['disagreement_reference']:.1%}, "
              f"{row['sample_condition']} {row['disagreement_condition']:.1%}")


def read_intervals(path):
    """Intervals chrom/start/end/name of a BED or a tab-separated table with a header (chrom start end, name
    optional)."""
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    has_header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    t = pd.read_csv(path, sep='\t', header=0 if has_header else None, comment='#')
    if has_header:
        cols = {c.lower(): c for c in t.columns}
        if not {'chrom', 'start', 'end'} <= set(cols):
            raise ValueError(f'regions: a table with a header needs chrom, start and end columns (got {list(t.columns)})')
        out = t[[cols['chrom'], cols['start'], cols['end']]].copy()
        out.columns = ['chrom', 'start', 'end']
        out['name'] = t[cols['name']].astype(str) if 'name' in cols else ''
    else:
        out = t.iloc[:, :3].copy()
        out.columns = ['chrom', 'start', 'end']
        out['name'] = t.iloc[:, 3].astype(str) if t.shape[1] > 3 else ''
    out['chrom'] = out.chrom.astype(str)
    out[['start', 'end']] = out[['start', 'end']].astype(np.int64)
    if not len(out):
        raise ValueError('regions: no interval in the file')
    return out.reset_index(drop=True)


def interval_mask(index, intervals):
    """(per bin: inside any interval, by overlap; per interval: the bins it overlaps) over a (chrom, start, end) index;
    chromosome names matched with or without chr."""
    chrom = index.get_level_values('chrom').to_numpy(str)
    start = index.get_level_values('start').to_numpy(np.int64)
    end = index.get_level_values('end').to_numpy(np.int64)
    names = name_map(intervals.chrom.unique(), np.unique(chrom), join=('regions', 'tracks'))
    inside = np.zeros(len(chrom), bool)
    members = []
    for r in intervals.itertuples(index=False):
        c = names.get(r.chrom)
        hit = (chrom == c) & (start < r.end) & (end > r.start) if c is not None else np.zeros(len(chrom), bool)
        inside |= hit
        members.append(hit)
    return inside, members


def _switch_counts(ref, con, m):
    """Counts of the condition-mean switching over bins m: A and B on the reference mean, those with the other sign
    on the condition mean."""
    a, b = m & (ref > 0), m & (ref < 0)
    return int(m.sum()), int(a.sum()), int((a & (con < 0)).sum()), int(b.sum()), int((b & (con > 0)).sum())


def scoped_switching(wide, groups, ref_cond, intervals, min_delta, consensus_switches):
    """(scoped rows, interval rows): the condition-mean switching of every other condition against ref_cond in the
    scopes genome / in regions / outside regions, among every bin and (min_delta) the bins with |delta| >= min_delta;
    per interval its counts and mean delta."""
    chrom = wide.index.get_level_values('chrom').to_numpy(str)
    means = {}
    for c in dict.fromkeys(groups.values()):
        cols = [l for l in wide.columns if groups[l] == c]
        means[c] = condition_mean(wide, cols)
    inside, members = interval_mask(wide.index, intervals) if intervals is not None else (None, [])
    genome = consensus_switches.set_index('condition')
    rows, per = [], []
    for c in means:
        if c == ref_cond:
            continue
        ref, con = means[ref_cond], means[c]
        ok = np.isfinite(ref) & np.isfinite(con) & (ref != 0) & (con != 0)
        delta = np.where(ok, con - ref, np.nan)
        flip = ok & ((ref > 0) != (con > 0))
        scopes = [('genome', ok)]
        if inside is not None:
            scopes += [('in_regions', ok & inside), ('outside_regions', ok & ~inside)]
        cuts = [None] + ([float(min_delta)] if min_delta is not None else [])
        for name, m0 in scopes:
            for cut in cuts:
                m = m0 & (np.abs(delta) >= cut) if cut is not None else m0
                n, na, nab, nb, nba = _switch_counts(ref, con, m)
                toward_a = int((m & (delta > 0)).sum())
                toward_b = int((m & (delta < 0)).sum())
                if name == 'genome' and cut is None:
                    main = genome.loc[c]
                    n_chroms, n_switch_chroms = main.mean_eligible_chroms, main.mean_switch_chroms
                    lo, hi = main.mean_direction_low, main.mean_direction_high
                else:
                    names, _, _, n_switch_chroms, ci = net_direction(ref, flip, m, chrom)
                    n_chroms, lo, hi = len(names), ci.get('low'), ci.get('high')
                rows.append({'condition': c, 'reference_condition': ref_cond, 'scope': name,
                             'min_delta': '' if cut is None else cut, 'bins': n, 'n_A': na, 'n_A_to_B': nab,
                             'frac_A_to_B': nab / na if na else np.nan, 'n_B': nb, 'n_B_to_A': nba,
                             'frac_B_to_A': nba / nb if nb else np.nan,
                             'switched_share': (nab + nba) / n if n else np.nan,
                             'direction': (nab - nba) / n if n else np.nan,
                             'direction_block_low': lo, 'direction_block_high': hi,
                             'n_chroms': n_chroms, 'n_switch_chroms': n_switch_chroms, 'mean_delta': float(np.nanmean(delta[m])) if n else np.nan,
                             'n_toward_A': toward_a, 'n_toward_B': toward_b})
        for k, (r, hit) in enumerate(zip(intervals.itertuples(index=False) if intervals is not None else [], members)):
            m = ok & hit
            n, na, nab, nb, nba = _switch_counts(ref, con, m)
            big = m & (np.abs(delta) >= float(min_delta)) if min_delta is not None else None
            per.append({'condition': c, 'reference_condition': ref_cond, 'interval': k + 1, 'chrom': r.chrom,
                        'start': int(r.start), 'end': int(r.end), 'name': r.name, 'bins': n, 'n_A_to_B': nab,
                        'n_B_to_A': nba, 'mean_delta': float(np.nanmean(delta[m])) if n else np.nan,
                        'mean_E1_reference': float(np.nanmean(ref[m])) if n else np.nan,
                        'mean_E1_condition': float(np.nanmean(con[m])) if n else np.nan,
                        'n_toward_A_min_delta': int((big & (delta > 0)).sum()) if big is not None else np.nan,
                        'n_toward_B_min_delta': int((big & (delta < 0)).sum()) if big is not None else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(per)


def scoped_lines(rows, n_intervals):
    """on_these_data sentences of scoped_switching: per condition the scopes side by side."""
    said = []
    for c, part in rows.groupby('condition', sort=False):
        bits = []
        for r in part.itertuples(index=False):
            where = {'genome': 'genome-wide', 'in_regions': f'in the {n_intervals} given regions',
                     'outside_regions': 'outside them'}[r.scope]
            cut = '' if r.min_delta == '' else f' with |delta E1| >= {r.min_delta:g}'
            ci = (f' [{r.direction_block_low:+.2%}, {r.direction_block_high:+.2%}]'
                  if r.direction_block_low is not None and np.isfinite(r.direction_block_low) else ' (no interval: '
                  'fewer than three chromosomes with switches)')
            bits.append(f'{where}{cut} ({r.bins:,} bins): A->B {r.n_A_to_B:,} of {r.n_A:,} A, B->A {r.n_B_to_A:,} of '
                        f'{r.n_B:,} B, (A->B - B->A) / bins {r.direction:+.2%}{ci}; mean delta E1 {r.mean_delta:+.3g}, '
                        f'{r.n_toward_A:,} bins toward A and {r.n_toward_B:,} toward B')
        said.append(f'{c} vs {part.reference_condition.iloc[0]}, condition means: ' + '; '.join(bits)
                    + ' (scoped_switching.tsv; the block interval resamples chromosomes, bins of one chromosome are no '
                    'independent units)')
    return said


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


def direction(a, b):
    """(A->B - B->A) / bins valid in both, A and B on track a: which way the signs differ, as a share of the bins."""
    ok = valid(a, b)
    if not ok.sum():
        return float('nan')
    fa, fb = a[ok] > 0, b[ok] > 0
    return float(((fa & ~fb).sum() - (~fa & fb).sum()) / ok.sum())


def switch_rates(a, b):
    ok = valid(a, b)
    fa, fb = a[ok] > 0, b[ok] > 0
    na, nb = int(fa.sum()), int((~fa).sum())
    nab, nba = int((fa & ~fb).sum()), int((~fa & fb).sum())
    return {'n_valid': int(ok.sum()), 'n_from_A': na, 'n_A_to_B': nab, 'frac_A_to_B': nab / na if na else np.nan,
            'n_from_B': nb, 'n_B_to_A': nba, 'frac_B_to_A': nba / nb if nb else np.nan}


def stratum_lines(pairs):
    """One note: the median over chromosomes of the per-chromosome E1 r (median_chrom_pearson) of the pairs of two
    conditions, within one registered stratum and across two, beside the pairs of one condition across two strata:
    with samples in several strata a pair across strata differs by its stratum too."""
    parts = []
    for label, m in (('two conditions, one stratum', (pairs.condition_a != pairs.condition_b) & pairs.same_stratum),
                     ('two conditions, two strata', (pairs.condition_a != pairs.condition_b) & ~pairs.same_stratum),
                     ('one condition, two strata', (pairs.condition_a == pairs.condition_b) & ~pairs.same_stratum)):
        v = pairs.loc[m, 'median_chrom_pearson'].dropna()
        if len(v):
            parts.append(f'{label} {v.median():.3f} ({v.min():.3f}-{v.max():.3f}, {len(v)} pairs)')
    return (['E1 r per chromosome (median over chromosomes) of pairs by registered stratum: ' + '; '.join(parts)
             + '. Per pair: pairs.tsv (stratum_a, stratum_b, same_stratum).'] if parts else [])


def label_exchange(wide, groups, units, ref_cond, seed=0):
    """label_exchange.tsv rows (module docstring): per other condition with two or more units that have samples in both
    conditions (the smallest p the labelings allow is printed beside p, so no unit count is required). The condition means are those of consensus_tables (bins where every sample of the two
    conditions has a finite, non-zero E1); exchanging a unit moves all its samples to the other side."""
    out = []
    ref_m = [l for l in wide.columns if groups[l] == ref_cond]
    for c in sorted({g for g in groups.values() if g != ref_cond}):
        con_m = [l for l in wide.columns if groups[l] == c]
        paired = sorted({units[l] for l in ref_m} & {units[l] for l in con_m}, key=str)
        if len(paired) < 2:
            continue
        X = wide[ref_m + con_m].to_numpy(float)
        ok = np.isfinite(X).all(axis=1) & (X != 0).all(axis=1)
        if not ok.any():
            continue
        R = wide.loc[ok, ref_m]
        C = wide.loc[ok, con_m]
        part = lambda frame, u: frame[[l for l in frame.columns if units[l] == u]]
        sum_r = R[[l for l in ref_m if units[l] not in paired]].sum(axis=1).to_numpy(float)
        sum_c = C[[l for l in con_m if units[l] not in paired]].sum(axis=1).to_numpy(float)
        n_r = sum(units[l] not in paired for l in ref_m)
        n_c = sum(units[l] not in paired for l in con_m)
        UR = np.column_stack([part(R, u).sum(axis=1).to_numpy(float) for u in paired])
        UC = np.column_stack([part(C, u).sum(axis=1).to_numpy(float) for u in paired])
        nR = np.array([part(R, u).shape[1] for u in paired], float)
        nC = np.array([part(C, u).shape[1] for u in paired], float)
        k = len(paired)
        if k <= EXCHANGE_EXACT_UNITS:
            F = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(float)      # row 0: the labels as given
            exact = True
        else:
            rng = np.random.default_rng(seed)
            F = np.vstack([np.zeros(k), rng.integers(0, 2, size=(EXCHANGE_DRAWS, k))]).astype(float)
            exact = False
        share, way = [], []
        bins = int(ok.sum())
        for i in range(0, len(F), EXCHANGE_CHUNK):
            f = F[i:i + EXCHANGE_CHUNK]
            mr = (sum_r[:, None] + UR @ (1 - f).T + UC @ f.T) / (n_r + (1 - f) @ nR + f @ nC)
            mc = (sum_c[:, None] + UC @ (1 - f).T + UR @ f.T) / (n_c + (1 - f) @ nC + f @ nR)
            ab = ((mr > 0) & (mc < 0)).sum(axis=0)
            ba = ((mr < 0) & (mc > 0)).sum(axis=0)
            share.append((ab + ba) / bins)
            way.append((ab - ba) / bins)
        share, way = np.concatenate(share), np.concatenate(way)
        out.append({'condition': c, 'reference_condition': ref_cond, 'units_exchanged': k,
                    'units': ','.join(map(str, paired)), 'labelings': len(F), 'exact': exact, 'bins': bins,
                    'switched_share': share[0], 'null_median_share': float(np.median(share)),
                    'p_share': float(np.mean(share >= share[0] - 1e-12)),
                    'direction': way[0], 'null_median_direction': float(np.median(way)),
                    'p_direction': float(np.mean(np.abs(way) >= abs(way[0]) - 1e-12)),
                    'smallest_p_share': float(np.mean(share >= share.max() - 1e-12)) if exact else np.nan,
                    'smallest_p_direction': float(np.mean(np.abs(way) >= np.abs(way).max() - 1e-12)) if exact else np.nan,
                    'labelings_distinct': (len(F) // 2 if not n_r and not n_c else len(F)) if exact else np.nan})
    return pd.DataFrame(out)


def exchange_line(row, ref_cond):
    """The label exchange of one condition as a fact line (on_these_data)."""
    n, labels = int(row['units_exchanged']), int(row['labelings'])
    if str(row['exact']).lower() == 'true':
        how = f"exact, all {labels:,} labelings ({int(row['labelings_distinct']):,} after grouping complements)"
        floor = f", exact minimum p {float(row['smallest_p_share']):.3g}"
        direction_floor = f", exact minimum p {float(row['smallest_p_direction']):.3g}"
    else:
        how = f"Monte Carlo, {labels - 1:,} random labelings plus the observed labeling"
        floor = direction_floor = f", Monte Carlo resolution {1 / labels:.3g}"
    return (f"{row['condition']} vs {ref_cond}, library-weighted condition means, exchanging labels within "
            f"{n} biological units represented on both sides ({how}; label_exchange.tsv): "
            f"switched share {float(row['switched_share']):.2%} vs exchanged median "
            f"{float(row['null_median_share']):.2%}, p {float(row['p_share']):.3g} (one-sided{floor}); "
            f"net direction (A->B - B->A) / bins {float(row['direction']):+.2%}, "
            f"p {float(row['p_direction']):.3g} (two-sided{direction_floor})")


def switching_criterion(rows, switches, ref_cond):
    """What these data say about the main reading (facts on_these_data): per other condition, the share of bins whose
    condition means differ in sign, beside the per-sample share against the reference samples of other units for that
    condition and for the reference samples among themselves (their own variation), and the same for the direction.
    The shared-reference scores describe sample variation. The inferential result is in label_exchange.tsv."""
    by = pd.DataFrame(rows)
    ref_sw = by.loc[(by.group == ref_cond) & ~by.same_unit_only, 'mean_switched_to_reference'].dropna()
    ref_dir = by.loc[(by.group == ref_cond) & ~by.same_unit_only, 'direction_to_reference'].dropna()
    said = []
    for _, row in switches.iterrows():
        c = row['condition']
        sw = by.loc[by.group == c, 'mean_switched_to_reference'].dropna()
        dr = by.loc[by.group == c, 'direction_to_reference'].dropna()
        if not len(sw):
            continue
        if len(ref_sw) < 2:
            said.append(f"{c} vs {ref_cond}: the condition means differ in sign in {row['switched_mean_sign_all']:.1%} of "
                        f"bins; fewer than two {ref_cond} samples of other units read the samples' own variation, so "
                        f"a split-half floor (compartment_split_half) is the only floor for this share")
            continue
        said.append(
            f"{c} vs {ref_cond}: the condition means differ in sign in {row['switched_mean_sign_all']:.1%} of bins; per "
            f"sample against the {ref_cond} samples of other units, another sign in median {sw.median():.1%} of bins for "
            f"{c} ({len(sw)}) and {ref_sw.median():.1%} among the {ref_cond} samples ({len(ref_sw)}, their own variation): "
            f"net direction (A->B - B->A) / bins: {c} {dr.median():+.2%}, {ref_cond} {ref_dir.median():+.2%}. "
            f"These ranges describe the shared-reference scores.")
    return said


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


def split_switching(job, groups, units, strata, labels, members, rows, out, tables, empty=None, index=None, primary_mask=None):
    """split_switching.tsv from the halves input (compartment_split_half results), the by_sample columns of each
    sample's split pairs (rows updated) and the on_these_data sentences. Pairs: every sample outside the reference
    condition against the reference samples (of its own stratum when it has one there), each with halves. A sample's
    halves are empty on its condition's bins left out of the comparison (`empty`: {condition: mask over `index`, the
    tracks' bins}), as in the consensus; bins_left_out counts those of them where all four halves had a value."""
    for row in rows:
        row.update(split_pairs=np.nan, split_pairs_at_chance=np.nan, split_pairs_no_call=np.nan,
                   split_same_way_share=np.nan, split_chance_share=np.nan, split_over_chance=np.nan)
    if not job['inputs'].get('halves'):
        return []
    halves = read_halves(job['inputs']['halves'], index.get_level_values('chrom').unique())
    if primary_mask is not None and not primary_mask.all():
        keep = index[primary_mask]
        halves = {sample: half.loc[half.index.isin(keep)] for sample, half in halves.items()}
    refs = [m for m in members if m in halves]
    out_rows = []
    for row in rows:
        s = row['sample']
        if s in members or s not in halves:
            continue
        mine = [m for m in refs if units[m] != units[s]] or refs
        if strata and any(strata[m] == strata[s] for m in mine):
            mine = [m for m in mine if strata[m] == strata[s]]
        mask = (empty or {}).get(groups[s])
        left = index[mask] if mask is not None else index[:0]
        mine_halves = halves[s].copy()
        mine_halves.loc[mine_halves.index.isin(left), ['E1_half1', 'E1_half2']] = np.nan
        got = []
        for m in mine:
            r = split_pair(halves[m], mine_halves)
            if r is not None:
                got.append({'condition': groups[s], 'reference_condition': groups[m], 'sample_reference': m,
                            'sample_condition': s, **({'stratum': strata.get(s, '')} if strata else {}), **r,
                            'bins_left_out': int(four_halves(halves[m], halves[s]).index.isin(left).sum())})
        if got:
            n = sum(g['bins'] for g in got)
            same = sum(g['n_same_way'] for g in got)
            exp = sum(g['expected_same_way'] for g in got)
            row.update(split_pairs=len(got), split_pairs_at_chance=sum(g['at_chance'] is True for g in got),
                       split_pairs_no_call=sum(g['at_chance'] is None for g in got),
                       split_same_way_share=same / n, split_chance_share=exp / n,
                       split_over_chance=same / exp if exp else np.nan)
        out_rows += got
    if not out_rows:
        return []
    pd.DataFrame(out_rows).to_csv(out / 'split_switching.tsv', sep='\t', index=False, float_format='%.6g')
    tables['split_switching'] = out / 'split_switching.tsv'
    return [split_line(r) for r in out_rows]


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
    if (job['inputs'].get('regions') or p.get('min_delta') is not None) and (
            not p.get('reference_condition') or len(set(groups.values())) < 2):
        raise ValueError('regions= and min_delta= read the switching between condition means: give reference_condition= '
                         'and samples of at least one other condition')
    if p.get('min_delta') is not None and float(p['min_delta']) < 0:
        raise ValueError(f"min_delta is an absolute change of E1 (>= 0) or null, got {p['min_delta']}")
    units = {it['label']: it.get('unit') or it['label'] for it in items}
    # the registered stratum of each sample (stratum_field: cohort, batch or series), when the samples span several:
    # a pair of two strata differs by its stratum as well as by its conditions
    strata = {it['label']: str(it.get('stratum') or '') for it in items}
    if len({v for v in strata.values() if v}) < 2:
        strata = {}
    controls = {it['label']: it.get('pair_with') or '' for it in items}
    frames, raw_frames, region_frames, names = [], {}, {}, {}
    for item in items:
        # the leading vectors beside the axis, when the track carries them: which vector the axis is per region; and
        # the view region each bin was decomposed in (compartment_eigenvector e1.tsv region)
        head = pd.read_csv(item['path'], sep='\t', nrows=0).columns
        raw_cols = [c for c in head if RAW.match(c)]
        extra = ['region'] if 'region' in head else []
        t = pd.read_csv(item['path'], sep='\t',
                        usecols=list(dict.fromkeys(['chrom', 'start', 'end', col, *raw_cols, *extra])),
                        dtype={'chrom': str, **({'region': str} if extra else {})})
        t = align_track(t, names, item['label']).set_index(['chrom', 'start', 'end'])
        frames.append(t[col].rename(item['label']))
        raw_frames[item['label']] = t[raw_cols]
        if extra:
            region_frames[item['label']] = t['region']
    wide = pd.concat(frames, axis=1)
    labels = list(wide.columns)
    arr = {l: wide[l].to_numpy(float) for l in labels}
    raw = {l: {c: f[c].reindex(wide.index).to_numpy(float) for c in f.columns} for l, f in raw_frames.items()}
    regions_of = {l: f.reindex(wide.index).to_numpy(object) for l, f in region_frames.items()}

    chrom = wide.index.get_level_values('chrom').to_numpy(str)
    chroms = list(dict.fromkeys(chrom))
    # which vector each axis is per pair and region, the signed r of every vector pair, and the regions where two maps'
    # axes are different structures: those bins are left out of every reading of that pair, and of the comparison of
    # the two conditions (they set one structure against another, not a switch)
    match, drop, region = axis_match(arr, raw, labels, groups, chrom, wide.index.get_level_values('start').to_numpy(np.int64),
                             regions_of)

    parts = chromosome_parts(chroms)
    part_masks = {name: np.isin(chrom, members) for name, members in parts.items()}
    primary = next(iter(parts))
    primary_mask = part_masks[primary]

    def cut(a, b, scope=primary_mask):
        m = drop.get((a, b))
        x, y = arr[a], arr[b]
        if m is not None:
            x, y = np.where(m, np.nan, x), np.where(m, np.nan, y)
        return x[scope], y[scope]

    rows, chrom_rows, part_pairs = [], [], []
    for a, b in combinations(labels, 2):
        xa, xb = cut(a, b)
        n, r, sw = pair_values(xa, xb)
        all_chroms = [x for x in chrom_values(*cut(a, b, slice(None)), chrom, chroms) if x['n']]
        chrom_rows += [{'sample_a': a, 'sample_b': b, **x} for x in all_chroms]
        per = [x for x in all_chroms if x['chrom'] in parts[primary]]
        for name, mask in part_masks.items():
            if name == primary:
                count, corr, switched = n, r, sw
            else:
                count, corr, switched = pair_values(*cut(a, b, mask))
            part_pairs.append({'part': name, 'chroms': ', '.join(parts[name]), 'sample_a': a, 'sample_b': b,
                               'condition_a': groups[a], 'condition_b': groups[b],
                               'n': count, 'pearson': corr, 'frac_switched': switched})
        rho = [x['spearman'] for x in per if np.isfinite(x['spearman'])]
        cr = [x['pearson'] for x in per if np.isfinite(x['pearson'])]
        rows.append({'sample_a': a, 'condition_a': groups[a], 'sample_b': b, 'condition_b': groups[b],
                     'same_unit': units[a] == units[b],
                     **({'stratum_a': strata[a], 'stratum_b': strata[b],
                         'same_stratum': bool(strata[a]) and strata[a] == strata[b]} if strata else {}),
                     'n': n, 'pearson': r, 'frac_switched': sw, 'kappa': kappa(xa, xb),
                     'bins_left_out': int((drop[(a, b)] & primary_mask & valid(arr[a], arr[b])).sum()) if (a, b) in drop else 0,
                     'spearman': spearman(xa, xb), 'n_chroms': len(cr),
                     'median_chrom_pearson': float(np.median(cr)) if cr else np.nan,
                     'median_chrom_spearman': float(np.median(rho)) if rho else np.nan})
    pairs = pd.DataFrame(rows)
    pd.DataFrame(part_pairs).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.10g')
    pairs.to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.10g')
    pd.DataFrame(chrom_rows).to_csv(out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.10g')
    window = p.get('window')
    if window is not None:
        window = int(window)
        if window <= 0:
            raise ValueError(f'window is a positive size in bp or null, got {window}')
        start = wide.index.get_level_values('start').to_numpy(np.int64)
        win_rows = [{'sample_a': a, 'condition_a': groups[a], 'sample_b': b, 'condition_b': groups[b], **x}
                    for a, b in combinations(labels, 2) for x in window_values(*cut(a, b, slice(None)), chrom, start, chroms, window)]
        pd.DataFrame(win_rows, columns=['sample_a', 'condition_a', 'sample_b', 'condition_b', 'chrom', 'start', 'end', 'n',
                                        'pearson', 'frac_switched']).to_csv(out / 'by_window.tsv', sep='\t', index=False,
                                                                            float_format='%.10g')
    by_condition, condition_lines = condition_r(pairs, labels, groups, units, p.get('reference_condition'))
    by_condition.to_csv(out / 'by_condition.tsv', sep='\t', index=False, float_format='%.10g')
    rows = [{'sample_from': a, 'condition_from': groups[a], 'sample_to': b, 'condition_to': groups[b],
             **switch_rates(*cut(a, b))} for a, b in permutations(labels, 2)]
    pd.DataFrame(rows).to_csv(out / 'class_switches.tsv', sep='\t', index=False, float_format='%.10g')

    masked = wide.loc[primary_mask].where(wide.loc[primary_mask] != 0)
    corr = masked.corr(method=p['method'], min_periods=100)
    for a, b in combinations(labels, 2):
        if (a, b) in drop:          # the pair without the regions of two structures
            xa, xb = (pd.Series(x).where(pd.Series(x) != 0) for x in cut(a, b))
            corr.loc[a, b] = corr.loc[b, a] = xa.corr(xb, method=p['method'], min_periods=100)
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
    tables = {'pairs': out / 'pairs.tsv', 'parts': out / 'parts.tsv', 'by_chrom': out / 'by_chrom.tsv', 'by_condition': out / 'by_condition.tsv', 'class_switches': out / 'class_switches.tsv',
              'correlation': out / 'correlation.tsv', 'clustering': out / 'clustering.tsv', 'linkage': out / 'linkage.tsv'}
    if window is not None:
        tables['by_window'] = out / 'by_window.tsv'
    facts = {'samples': labels, 'bins_any': int(masked.notna().any(axis=1).sum()),
             'bins_all': int(masked.notna().all(axis=1).sum()), 'method': p['method'], 'linkage': p['linkage'],
             'window': window}
    notes = condition_lines
    unit_pairs, unit_lines = unit_libraries(pairs)
    notes += unit_lines
    if unit_lines:
        facts['libraries_of_one_unit'] = unit_lines[0]
    if strata:
        facts['strata'] = {'field': p.get('stratum_field'), 'by_sample': strata}
        notes += stratum_lines(pairs)
    if match is not None:
        match.to_csv(out / 'axis_match.tsv', sep='\t', index=False, float_format='%.6g')
        tables['axis_match'] = out / 'axis_match.tsv'
        facts['axis_match'] = {'pair_regions': int(match.other_structure.notna().sum()),
                               'regions': 'each pair on the view regions its maps were decomposed in (e1.tsv region)',
                               'tracks_not_read': [l for l in labels if not (raw.get(l) and l in regions_of)]}
        facts['other_structure'] = {
            'rule': f'the two axes r^2 < {SHARED_R2} while one axis and a differently numbered vector of the other map '
                    f'have r^2 > {SHARED_R2} (either way)',
            'pair_regions': int((match.other_structure == True).sum())}  # noqa: E712
    else:
        facts['axis_match'] = {'why_not': 'fewer than two tracks carry their leading vectors (E1_raw, E2_raw, ...) and '
                                          'their region column'}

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
            vals = [pair_values(*cut(s, m)) for m in others]
            # a sample with its own registered control in the reference condition (pair_with) is also read against that
            # control alone (mainline A52): leaving out the own unit above leaves the donor difference in the mean
            own = controls.get(s, '')
            own_vals = pair_values(*cut(s, own)) if own in arr and groups.get(own) == ref_cond else None
            row = {'sample': s, 'group': groups[s], 'n_compared': len(others), 'same_unit_only': same,
                   'n_other_stratum': sum(strata[m] != strata[s] for m in others) if strata else np.nan,
                   'mean_r_to_reference': float(np.mean([v[1] for v in vals])) if vals else float('nan'),
                   'mean_switched_to_reference': float(np.mean([v[2] for v in vals])) if vals else float('nan'),
                   'direction_to_reference': float(np.mean([direction(*cut(m, s)) for m in others])) if others
                   else float('nan'),
                   'kappa_to_reference': float(np.nanmean([kappa(*cut(m, s)) for m in others]))
                   if others and np.isfinite([kappa(*cut(m, s)) for m in others]).any() else float('nan'),
                   'r_to_reference_min': float(np.nanmin([v[1] for v in vals])) if vals and np.isfinite(
                       [v[1] for v in vals]).any() else float('nan'),
                   'within_unit': '; '.join(f'{s} vs {o}: r {r:.3f} (per chromosome, median {mc:.3f})'
                                            for o, r, mc, _ in unit_pairs.get(s, [])),
                   'r_within_unit': float(np.mean([r for _, r, _, _ in unit_pairs[s]])) if unit_pairs.get(s)
                   else float('nan'),
                   'own_control': own if own_vals else '',
                   'r_to_own_control': own_vals[1] if own_vals else float('nan'),
                   'switched_to_own_control': own_vals[2] if own_vals else float('nan'),
                   'kappa_to_own_control': kappa(*cut(own, s)) if own_vals else float('nan'),
                   'direction_to_own_control': direction(*cut(own, s)) if own_vals else float('nan')}
            if match is not None and raw.get(s):
                row.update(structure_cells(match, s, others))
            rows.append(row)
        # per other condition, the bins left out of its comparison with the reference: those of a region where a map
        # of it and a reference map have axes of different structures; every sample of the condition is empty there
        cdrop = {}
        for (a, b), m in drop.items():
            if groups[b] == ref_cond and groups[a] != ref_cond:
                cdrop[groups[a]] = cdrop.get(groups[a], np.zeros(len(chrom), bool)) | m
        compared = wide.copy()
        excluded = {}
        ref_mean = condition_mean(wide, members) if cdrop else None
        for c, m in cdrop.items():
            cols = [l for l in labels if groups[l] == c]
            affected = m & primary_mask & valid(ref_mean, condition_mean(wide, cols))
            excluded[c] = (int(affected.sum()), '; '.join(sorted(set(region[affected]))))
            compared.loc[m, cols] = np.nan
        split_said = split_switching(job, groups, units, strata, labels, members, rows, out, tables, cdrop, wide.index, primary_mask)
        held = read_heldout(job['inputs'].get('split_summary'))
        if job['inputs'].get('split_chroms'):
            pd.DataFrame(heldout_change(job['inputs']['split_chroms'], ref_cond)).to_csv(
                out / 'heldout_change.tsv', sep='\t', index=False, float_format='%.10g')
            tables['heldout_change'] = out / 'heldout_change.tsv'
        none = (np.nan, np.nan, np.nan)
        for r in rows:
            h, lo, hi = next(iter(held[r['sample']].values())) if r['sample'] in held else none
            r.update(heldout_strength=h, heldout_low=lo, heldout_high=hi,
                     own_segregation=own_segregation(gated(r['mean_r_to_reference']), h, lo, hi))
        # every other part (a sex chromosome, a phased copy) through the same gate and state, on its own bins and its
        # own held-out strength
        part_rows = []
        for name, mask in part_masks.items():
            if name == primary:
                continue
            for r in rows:
                s = r['sample']
                others = [m for m in members if m != s and units[m] != units[s]] or [m for m in members if m != s]
                rs = [pair_values(*cut(s, m, mask))[1] for m in others]
                r_ref = float(np.nanmean(rs)) if np.isfinite(rs).any() else float('nan')
                h, lo, hi = held.get(s, {}).get(name, none)
                part_rows.append({'sample': s, 'group': groups[s], 'part': name, 'chroms': ', '.join(parts[name]),
                                  'mean_r_to_reference': r_ref, 'shares_little': gated(r_ref), 'heldout_strength': h,
                                  'heldout_low': lo, 'heldout_high': hi,
                                  'own_segregation': own_segregation(gated(r_ref), h, lo, hi)})
        if part_rows:
            pd.DataFrame(part_rows).to_csv(out / 'by_sample_parts.tsv', sep='\t', index=False, float_format='%.10g')
            tables['by_sample_parts'] = out / 'by_sample_parts.tsv'
        collapsed = [r for r in rows if gated(r['mean_r_to_reference'])]
        collapse_said = [f"{r['sample']}: its E1 r with the {ref_cond} samples is {r['mean_r_to_reference']:.3f}, under "
                         f"16 % of the variance shared, so its sign differences against them ({r['mean_switched_to_reference']:.1%} "
                         f"of bins) are not read as switches; on its own E1: {r['own_segregation']}"
                         + (f" (held-out strength {r['heldout_strength']:.2f} [{r['heldout_low']:.2f}, {r['heldout_high']:.2f}])"
                            if np.isfinite(r['heldout_low']) else '') for r in collapsed]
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
            summaries = {name: consensus_tables(compared.loc[mask], groups, ref_cond) for name, mask in part_masks.items()}
            _, switches, by_strength, single = summaries[primary]
            cbins = pd.concat([one[0].assign(part=name, primary_part=name == primary)
                               for name, one in summaries.items()], ignore_index=True)
            part_switches = pd.concat([one[1].assign(part=name, chroms=', '.join(parts[name]))
                                       for name, one in summaries.items()], ignore_index=True)
            part_switches.to_csv(out / 'switching_by_part.tsv', sep='\t', index=False, float_format='%.6g')
            tables['switching_by_part'] = out / 'switching_by_part.tsv'
            switches[['bins_left_out', 'regions_left_out']] = [excluded.get(c, (0, '')) for c in switches.condition]
            said = switching_criterion(rows, switches, ref_cond)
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
                    f"differs in {row['switched_mean_sign_weak']:.4f}. On the condition means (every bin, none set aside "
                    f"for a sample that disagrees): A to B {row['mean_A_to_B']:.4f} ({row['n_mean_A_to_B']} of "
                    f"{row['n_mean_A']}), B to A {row['mean_B_to_A']:.4f} ({row['n_mean_B_to_A']} of {row['n_mean_B']})")
            if single:
                notes.append(f'{", ".join(single)}: one sample, so its consensus class is that sample\'s sign (agreement '
                             'between replicates cannot be checked there)')
            exchanged = label_exchange(compared.loc[primary_mask], groups, units, ref_cond)
            if len(exchanged):
                exchanged.to_csv(out / 'label_exchange.tsv', sep='\t', index=False, float_format='%.6g')
                tables['label_exchange'] = out / 'label_exchange.tsv'
                said += [exchange_line(x, ref_cond) for x in exchanged.to_dict('records')]
            if (job['inputs'].get('regions') or p.get('min_delta') is not None):
                intervals = read_intervals(job['inputs']['regions']) if job['inputs'].get('regions') else None
                scoped, per_interval = scoped_switching(compared.loc[primary_mask], groups, ref_cond, intervals, p.get('min_delta'), switches)
                scoped.to_csv(out / 'scoped_switching.tsv', sep='\t', index=False, float_format='%.6g')
                tables['scoped_switching'] = out / 'scoped_switching.tsv'
                if intervals is not None:
                    per_interval.to_csv(out / 'by_interval.tsv', sep='\t', index=False, float_format='%.6g')
                    tables['by_interval'] = out / 'by_interval.tsv'
                said += scoped_lines(scoped, 0 if intervals is None else len(intervals))
                facts['scope'] = {'regions': None if intervals is None else int(len(intervals)),
                                  'min_delta': p.get('min_delta'),
                                  'delta': 'condition-mean E1 minus reference-condition mean E1, in the track\'s units'}
            said = collapse_said + split_said + unit_lines + said
            if said:            # printed under the main reading of the Result (facts on_these_data)
                facts['on_these_data'] = said
        elif collapse_said or split_said:
            facts['on_these_data'] = collapse_said + split_said + unit_lines

    if job['inputs'].get('reference'):
        ref = pd.read_csv(job['inputs']['reference'], sep='\t')
        ref = align_chroms(ref, chroms, ('reference', 'tracks'))
        ref = ref.set_index(['chrom', 'start', 'end'])['E1'].reindex(wide.index).to_numpy(float)
        rows = []
        for label in labels:
            n, r, sw = pair_values(arr[label][primary_mask], ref[primary_mask])
            rates = switch_rates(ref[primary_mask], arr[label][primary_mask])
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

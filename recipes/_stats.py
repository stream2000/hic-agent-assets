"""The statistics layer (stage 3, step 1): tests, effects, intervals and corrections for comparing conditions.

Plain Python with numpy and scipy, and no `hicagent` import, so the file can move to a genomics set unchanged
(stage-3 DESIGN §2.4; the same rule and import check as `rules/`).

Every function takes plain arrays and returns a plain dict (numbers, strings, lists, None): the statistic, `p`, the
floor `p_floor` where one applies, the `unit` the test counts, `n` per side, and the `method` name. No hicagent object
goes in or out.

What each test counts (the unit), and what its p is:
  rank_sum_positions     positions (mean of the condition's samples). The default for a declared per-position table.
  rank_sum_samples       independent samples (replicates): the exact rank-sum over one value per sample, with the
                         Hodges-Lehmann shift. The default for a measure whose table gives one value per sample.
  van_elteren            independent samples inside strata (a registry `cohort`): the stratified rank-sum.
  replicate_permutation  independent samples (replicates); `strata=` permutes within strata. A named option.
  distance_permutation   independent samples, tested through a table of sample-pair values (SCC, retention).
  sign_flip              sample pairs (a treated sample and its own control).
  jonckheere_terpstra, page, kendall_trend
                         ordered conditions, as named options.
  block_interval         blocks of the genome (chromosomes): a percentile interval of any statistic of sums over
                         loci, the loci of one chromosome drawn together (not a test; one map per condition is enough).

p-values from random draws are (1 + b) / (1 + B), never 0 (Phipson & Smyth 2010). Exact enumeration is used when the
number of assignments is at most EXACT_LIMIT (12 vs 12, DESIGN §8); above it there are B = 9,999 seeded draws, and the
result says `exact: False`, the B and the seed.

Two-sided p-values of the label and sign tests are twice the smaller one-sided tail (capped at 1). That keeps every p at
or above the floor of DESIGN §2.3 (2 / number of assignments), whatever the values are, and makes the test antisymmetric
(swapping the two groups keeps p). The tests of compare (rank_sum_samples, van_elteren, sign_flip,
partially_paired_permutation) also give both tails (`tails`): p_greater (the condition above the reference), p_less
(below) and their floor p_floor_one_sided (1 / number of assignments, or 1 / (B + 1) from draws), with `exact`.

A design with two label assignments or fewer (one unit a side, one pair) gives a two-sided p of 1 whatever the values:
there is no test and these functions raise TooSmallForTest; `describe_small` gives the values and ranges instead. Two
units a side is a test (2 vs 2: one-sided floor 1/6, two-sided 1/3), with each value beside it."""
import itertools
import math
from collections import Counter

import numpy as np
from scipy import stats as _sp

EXACT_LIMIT = math.comb(24, 12)       # exact enumeration up to 12 vs 12 (DESIGN §8); above it, Monte Carlo
EXACT_SIGN_FLIP_PAIRS = 20            # 2**20 sign vectors
EXACT_TREND_LIMIT = 500_000           # label arrangements of the Jonckheere-Terpstra test
EXACT_KENDALL_POINTS = 9              # 9! orderings
# library choice [A087]
MC_DRAWS = 9_999
MIN_N_FOR_TEST = 3                    # rank_sum_positions, the trend and paired-subject tests: n <= 2 has no p (compare's
                                      # tests stop only at two assignments or fewer: no_test)
POSITIONS = "positions (mean of the condition's samples)"
_CHUNK = 20_000


class TooSmallForTest(ValueError):
    """The design allows no p-value (n <= 2 on a side for the tests that keep MIN_N_FOR_TEST; two assignments or fewer
    for compare's tests, `no_test`). Use describe_small."""


def no_test(assignments, what):
    """Raise TooSmallForTest where the design has two label assignments or fewer (1 vs 1, one pair): its two-sided p
    is 1 whatever the values."""
    if assignments <= 2:
        raise TooSmallForTest(f'{what}: {assignments} label assignments, so no p below 1; use describe_small')


def tails(p_ge, p_le, exact, ntot):
    """Both one-sided p-values and the two-sided one of a permutation distribution: p_greater = P(statistic >=
    observed) (the condition above the reference), p_less = P(<= observed), p = twice the smaller (capped at 1), and the
    one-sided floor 1 / ntot (ntot: the assignments, or B + 1 with the observed labeling from draws)."""
    return {'p': float(min(1.0, 2.0 * min(p_ge, p_le))), 'p_greater': float(p_ge), 'p_less': float(p_le),
            'p_floor_one_sided': 1.0 / ntot, 'exact': bool(exact)}


def parametric_p(reference=None, condition=None, *, differences=None, effect_kind='difference'):
    """(p, name) of the usual parametric test beside a permutation p, printed as a labelled aside, never the test:
    Welch's t-test of two groups, or the one-sample t-test of paired differences, on the effect's scale (log2 values for
    a log2 ratio). It assumes normal unit values. (None, '') with fewer than two values a side or two differences, or no
    spread."""
    log = (lambda v: np.log2(np.asarray(v, float))) if effect_kind == 'log2_ratio' else (lambda v: np.asarray(v, float))
    with np.errstate(all='ignore'):
        if differences is not None:
            d = np.asarray(differences, float)
            d = d[np.isfinite(d)]
            if d.size < 2:
                return None, ''
            res, name = _sp.ttest_1samp(d, 0.0), 'paired t-test (assumes normal differences)'
        else:
            r, c = log(reference), log(condition)
            r, c = r[np.isfinite(r)], c[np.isfinite(c)]
            if min(r.size, c.size) < 2:
                return None, ''
            res, name = _sp.ttest_ind(c, r, equal_var=False), 'Welch t-test (assumes normal unit values)'
    p = float(res.pvalue)
    return (p, name) if np.isfinite(p) else (None, '')


# ----------------------------------------------------------------------------------------------------- the floors


def exact_floor(n1, n2):
    """The two-sided floor of an exact two-group test (label permutation or exact rank-sum): 2 / C(n1 + n2, n1), at most 1
    (DESIGN §2.3). 3 vs 3: 0.10; 4 vs 4: 0.0286; 4 vs 6: 0.0095; 6 vs 6: 0.0022."""
    return min(1.0, 2.0 / math.comb(int(n1) + int(n2), int(n1)))


def sign_flip_floor(n_pairs):
    """The two-sided floor of the paired sign-flip test: 2 / 2**n = 2**(1 - n), at most 1."""
    return min(1.0, 2.0 ** (1 - int(n_pairs)))


def monte_carlo_floor(B):
    """The floor of a p from B random draws: 1 / (B + 1) one-sided, twice that two-sided."""
    return 1.0 / (int(B) + 1)


def _finite(values, what):
    a = np.asarray(values, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError(f'{what}: no finite values')
    return a


def _effect(cond_mean, ref_mean, kind):
    if kind == 'difference':
        return float(cond_mean - ref_mean)
    if kind == 'log2_ratio':
        if cond_mean <= 0 or ref_mean <= 0:
            raise ValueError('a log2 ratio needs positive values on both sides')
        return float(np.log2(cond_mean / ref_mean))
    raise ValueError(f"effect_kind must be 'difference' or 'log2_ratio', not {kind!r}")


# ------------------------------------------------------------------------------------------------ the rank-sum


def rank_sum_positions(reference, condition, *, effect_kind='difference'):
    """A two-sided rank-sum (Mann-Whitney) test over a measure's positions, between two conditions. The default test of
    stage 3. The survey counted 25 of 79 papers testing positions of pooled maps, including about 14 rank-sum, 6 t and
    3 KS tests. Two of 79 used samples as the unit. Zero used the replicate ruler (science-defaults work/C/survey79.tsv).

    `reference` and `condition` hold one value per position, computed by the caller as the mean over the condition's
    samples. `n` counts finite position values. The p describes a difference at the position level.

    The effect is condition minus reference of the means, or the log2 of their ratio when effect_kind is 'log2_ratio'
    (positive values). `auc` is P(condition > reference) with ties half: the rank-sum's own effect size. p is exact when
    both sides have at most 8 positions and no ties, otherwise the normal approximation with continuity correction
    (scipy's mannwhitneyu, method 'auto'); `p_method` says which."""
    ref = _finite(reference, 'reference')
    cond = _finite(condition, 'condition')
    effect = _effect(cond.mean(), ref.mean(), effect_kind)
    res = _sp.mannwhitneyu(cond, ref, alternative='two-sided', method='auto')
    # library choice [A471]
    exact = bool(max(ref.size, cond.size) <= 8 and np.unique(np.concatenate([ref, cond])).size == ref.size + cond.size)
    return {'method': 'rank_sum', 'p_method': 'exact' if exact else 'asymptotic', 'statistic': float(res.statistic),
            'statistic_name': 'U of the condition', 'p': float(res.pvalue),
            'p_floor': exact_floor(ref.size, cond.size) if exact else None,
            'effect': effect, 'effect_kind': effect_kind, 'auc': float(res.statistic / (ref.size * cond.size)),
            'unit': POSITIONS, 'n': {'reference': int(ref.size), 'condition': int(cond.size)},
            'note': f'the test counts {POSITIONS}'}


# -------------------------------------------------------------------------------------- the label permutation


def _assignments(N, k):
    """Every k-subset of range(N), as int arrays of shape (<=_CHUNK, k), in chunks."""
    it = itertools.combinations(range(N), k)
    while True:
        block = list(itertools.islice(it, _CHUNK))
        if not block:
            return
        yield np.array(block, dtype=np.int16)


def _subset_sums(ref, cond, exact, B, rng):
    """For every label assignment (all C of them, or B random ones) the sum of the reference values and the sum of the
    condition values that land in the 'condition' label, and how many original condition members that is (k)."""
    nr, nc = ref.size, cond.size
    N = nr + nc
    x = np.concatenate([ref, np.zeros(nc)])           # the reference part of the pooled vector
    z = np.concatenate([np.zeros(nr), cond])          # the condition part
    sx, sz, kk = [], [], []
    if exact:
        blocks = _assignments(N, nc)
    else:
        keys = rng.random((B, N))
        blocks = iter([np.argsort(keys, axis=1)[:, :nc]])
    for idx in blocks:
        sx.append(x[idx].sum(axis=1))
        sz.append(z[idx].sum(axis=1))
        kk.append((idx >= nr).sum(axis=1))
    return np.concatenate(sx), np.concatenate(sz), np.concatenate(kk)


def _strata_groups(reference, condition, strata):
    """{label: (reference values, condition values)} from the two value lists and `strata` = (the stratum label of each
    reference value, that of each condition value); a value that is not finite is left out with its label."""
    ref_labels, cond_labels = strata
    out = {}
    for side, (values, labels) in enumerate(((reference, ref_labels), (condition, cond_labels))):
        v = np.asarray(values, dtype=float).ravel()
        if len(labels) != v.size:
            raise ValueError('strata: one label per value, for the reference and for the condition')
        for x, label in zip(v, labels):
            if np.isfinite(x):
                out.setdefault(label, ([], []))[side].append(float(x))
    return out


def replicate_permutation(reference, condition, *, effect_kind='difference', alpha=0.05, exact_limit=EXACT_LIMIT,
                          B=MC_DRAWS, seed=0, strata=None):
    """Two-sided label permutation over replicate-level values (one value per independent sample): the named option of
    sites 1-3 (precedent: Gassler 2017). Exact enumeration of the C(n1+n2, n1) label assignments up to `exact_limit`,
    otherwise B seeded Monte Carlo draws (p = (1 + b) / (1 + B)).

    The statistic is the difference of group means (condition minus reference), or the log2 ratio of the means. The two
    orderings of assignments are the same, so p is the same; `effect_kind` says what the effect is and what the interval
    is on. The interval comes from inverting the test for a shift (difference) or a ratio (Ernst 2004 sec. 3): every
    assignment crosses the observed one at one value of the shift, so the bounds are the m-th smallest and largest
    crossings. Its achieved level is 1 - 2m / C (`ci_level`), which can be below the asked 1 - alpha at small n:
    at 3 vs 3 the finite intervals reach 90 %, not 95 %. A bound is None when the draws cannot bound it.

    The floor is `p_floor`: 2 / C exact, 2 / (B + 1) Monte Carlo. n <= 2 on a side raises TooSmallForTest.

    `strata=(the stratum of each reference value, the stratum of each condition value)` permutes the labels only inside a
    stratum (Good 2005): C is the product of the strata's C(N_s, n_s), the statistic is still the sum of the condition's
    values (which is the precision-weighted sum of the strata's differences), and `effect` is the weighted mean of the
    strata's differences, with weights n_ref n_cond / N_s. A stratum with one side empty compares nothing and is left out
    (`strata_dropped`); n <= 2 on a side is counted over the strata used. Strata take the difference effect only."""
    if strata is None:
        ref = _finite(reference, 'reference')
        cond = _finite(condition, 'condition')
        used, dropped = None, None
    else:
        if effect_kind != 'difference':
            raise ValueError("a stratified permutation reports a difference (effect_kind 'difference')")
        used, dropped = _strata_sides(_strata_groups(reference, condition, strata))
        if not used:
            raise ValueError('strata: no stratum has values on both sides')
        ref = np.concatenate([r for _, r, _c in used])
        cond = np.concatenate([c for _, _r, c in used])
    nr, nc = ref.size, cond.size
    if min(nr, nc) < MIN_N_FOR_TEST:
        raise TooSmallForTest(f'{nr} vs {nc}: n <= 2 on a side has no p-value; use describe_small')
    if effect_kind == 'log2_ratio' and (ref.min() <= 0 or cond.min() <= 0):
        raise ValueError('a log2 ratio needs positive values on both sides')
    rng = np.random.default_rng(seed)
    if used is None:
        effect = _effect(cond.mean(), ref.mean(), effect_kind)
        C = math.comb(nr + nc, nc)
        exact = C <= exact_limit
        sx, sz, kk = _subset_sums(ref, cond, exact, B, rng)
    else:
        weights = [r.size * c.size / (r.size + c.size) for _, r, c in used]
        effect = float(sum(w * (c.mean() - r.mean()) for w, (_, r, c) in zip(weights, used)) / sum(weights))
        C = 1
        for _, r, c in used:
            C *= math.comb(r.size + c.size, c.size)
        exact = C <= exact_limit
        sx = sz = kk = None
        for _, r, c in used:
            part = _subset_sums(r, c, exact, B, rng)
            if sx is None:
                sx, sz, kk = part
            elif exact:
                sx, sz, kk = (np.add.outer(a, b).ravel() for a, b in zip((sx, sz, kk), part))
            else:
                sx, sz, kk = sx + part[0], sz + part[1], kk + part[2]
    obs_sum = float(cond.sum())
    tol = 1e-9 * max(float(np.ptp(np.concatenate([ref, cond]))) * nc, 1e-300)
    s = sx + sz
    ntot = C if exact else B + 1
    extra = 0 if exact else 1
    # library choice [A099]
    p_ge = (extra + int((s >= obs_sum - tol).sum())) / ntot
    p_le = (extra + int((s <= obs_sum + tol).sum())) / ntot
    p = min(1.0, 2.0 * min(p_ge, p_le))
    # test inversion: the crossing of every assignment that is not the observed one
    others = kk < nc
    q0 = extra + int((~others).sum())                 # assignments that always count as equal to the observed one
    sxo, szo, ko = sx[others], sz[others], kk[others]
    if effect_kind == 'difference':
        crossing = ((cond.sum() - szo) - sxo) / (nc - ko)
    else:
        crossing = (cond.sum() - szo) / sxo
    m = max(1, int(math.floor(alpha * ntot / 2)))
    need = m - q0 + 1
    low = high = None
    if 1 <= need <= crossing.size:
        srt = np.sort(crossing)
        low, high = float(srt[need - 1]), float(srt[crossing.size - need])
        if effect_kind == 'log2_ratio':
            low, high = float(np.log2(low)), float(np.log2(high))
    out = {'method': 'permutation_exact' if exact else 'permutation_mc', 'exact': exact,
           'statistic': effect, 'statistic_name': 'difference of means' if effect_kind == 'difference' else 'log2 ratio of means',
           'p': float(p), 'p_floor': 2.0 / C if exact else 2.0 / (B + 1),
           'effect': effect, 'effect_kind': effect_kind, 'ci_low': low, 'ci_high': high,
           'ci_level': 1.0 - 2.0 * m / ntot, 'ci_level_requested': 1.0 - alpha,
           'ci_method': 'test inversion (Ernst 2004)' + ('' if exact else ', Monte Carlo'),
           'n_assignments': C if exact else None, 'n_draws': None if exact else int(B), 'seed': None if exact else int(seed),
           'unit': 'replicates', 'n': {'reference': nr, 'condition': nc}}
    if used is not None:
        out.update(strata=[{'stratum': label, 'n_reference': int(r.size), 'n_condition': int(c.size),
                            'effect': float(c.mean() - r.mean()), 'weight': float(r.size * c.size / (r.size + c.size))}
                           for label, r, c in used],
                   strata_dropped=dropped)
        out['statistic_name'] = 'weighted difference of the strata\'s means'
    return out


# ----------------------------------------------------------------------- the exact rank-sum over samples (strata)


def _mann_whitney_counts(m, n):
    """counts[u]: the number of the C(m + n, m) arrangements of two samples of sizes m and n whose Mann-Whitney U is u (no
    ties), u = 0 .. m n. The coefficients of the Gaussian binomial [m + n choose m] in q, by exact integer arithmetic."""
    top = m * n
    poly = [1] + [0] * top
    for i in range(1, m + 1):
        a = n + i
        poly = [poly[j] - (poly[j - a] if j >= a else 0) for j in range(top + 1)]       # times (1 - q**(n + i))
        for j in range(i, top + 1):                                                       # divided by (1 - q**i)
            poly[j] += poly[j - i]
    return poly


def _rank_sums(ranks, k, exact, B, rng):
    """The sum of the ranks that land in the k-member label, for every k-subset of the ranks (exact) or B random ones."""
    N = ranks.size
    if exact:
        return np.concatenate([ranks[idx].sum(axis=1) for idx in _assignments(N, k)])
    return ranks[np.argsort(rng.random((B, N)), axis=1)[:, :k]].sum(axis=1)


def _rank_values(ref, cond, effect_kind):
    """The values the rank tests work on: the values, or their log2 for a ratio (ranks do not change; the shift is then a
    log2 fold)."""
    if effect_kind == 'difference':
        return ref, cond
    if effect_kind == 'log2_ratio':
        if ref.min() <= 0 or cond.min() <= 0:
            raise ValueError('a log2 ratio needs positive values on both sides')
        return np.log2(ref), np.log2(cond)
    raise ValueError(f"effect_kind must be 'difference' or 'log2_ratio', not {effect_kind!r}")


def rank_sum_samples(reference, condition, *, effect_kind='difference', alpha=0.05, exact_limit=EXACT_LIMIT, B=MC_DRAWS,
                     seed=0):
    """The exact rank-sum test over replicate-level values (one value per independent sample): the default of a measure
    whose table gives one number per sample. The unit is `replicates`, so unlike `rank_sum_positions` its p is replicate
    evidence. The statistic is the sum of the midranks of the condition's values; p is exact over the C(n1 + n2, n1) label
    assignments, conditional on ties (ties take midranks), up to `exact_limit`, otherwise B seeded draws
    (p = (1 + b) / (1 + B)). Two-sided p is twice the smaller tail, capped at 1; the floor is 2 / C (`p_floor`): 3 vs 3
    0.10, 4 vs 4 0.029, 7 vs 12 (a tumour-normal set) 2 / 50,388.

    The effect is the Hodges-Lehmann shift: the median of all n1 n2 differences (condition minus reference), or of the
    differences of the log2 values for effect_kind 'log2_ratio'. Its interval inverts the Mann-Whitney test: the k-th
    smallest and largest of those differences, k the largest with P(U <= k - 1) <= alpha / 2 (never below 1, so a small n
    gets its widest interval). `ci_level` is the achieved level 1 - 2 P(U <= k - 1), which is below the asked 1 - alpha
    at small n (3 vs 3: [min, max] at 90 %); it assumes no ties.

    One unit a side raises TooSmallForTest (no_test); with two or fewer on a side each value is given beside the p."""
    ref = _finite(reference, 'reference')
    cond = _finite(condition, 'condition')
    nr, nc = ref.size, cond.size
    C = math.comb(nr + nc, nc)
    no_test(C, f'{nr} vs {nc}')
    ref_v, cond_v = _rank_values(ref, cond, effect_kind)
    ranks = _sp.rankdata(np.concatenate([ref_v, cond_v]))
    observed = float(ranks[nr:].sum())
    exact = C <= exact_limit
    sums = _rank_sums(ranks, nc, exact, B, np.random.default_rng(seed))
    ntot, extra = (C, 0) if exact else (B + 1, 1)
    tol = 1e-9 * max(float(ranks.sum()), 1.0)
    p_ge = (extra + int((sums >= observed - tol).sum())) / ntot
    p_le = (extra + int((sums <= observed + tol).sum())) / ntot
    diffs = np.sort((cond_v[:, None] - ref_v[None, :]).ravel())
    counts = _mann_whitney_counts(nr, nc)
    cum, running = [], 0
    for c in counts:
        running += c
        cum.append(running / C)
    # library choice [A095]
    k = max([1] + [u + 1 for u, c in enumerate(cum) if c <= alpha / 2])
    level = 1.0 - 2.0 * cum[k - 1]
    u_obs = observed - nc * (nc + 1) / 2.0
    small = {'reference_values': [float(x) for x in ref], 'condition_values': [float(x) for x in cond]} \
        if min(nr, nc) <= 2 else {}
    return {'method': 'rank_sum_samples_exact' if exact else 'rank_sum_samples_mc', **tails(p_ge, p_le, exact, ntot),
            'statistic': observed, 'statistic_name': 'rank sum of the condition', **small,
            'p_floor': 2.0 / C if exact else 2.0 / (B + 1),
            'effect': float(np.median(diffs)), 'effect_kind': effect_kind,
            'ci_low': float(diffs[k - 1]), 'ci_high': float(diffs[diffs.size - k]), 'ci_level': float(level),
            'ci_level_requested': 1.0 - alpha, 'ci_method': 'Hodges-Lehmann shift, Mann-Whitney inversion (no ties)',
            'auc': float(u_obs / (nr * nc)),
            'n_assignments': C if exact else None, 'n_draws': None if exact else int(B), 'seed': None if exact else int(seed),
            'unit': 'replicates', 'n': {'reference': nr, 'condition': nc}}


def _strata_sides(strata_groups):
    """[(label, reference array, condition array)] of the strata with a value on both sides, and the labels of the others
    (a stratum with one side empty compares nothing), from {label: (reference values, condition values)}."""
    used, dropped = [], []
    for label, (ref, cond) in strata_groups.items():
        r = np.asarray(ref, dtype=float).ravel()
        c = np.asarray(cond, dtype=float).ravel()
        r, c = r[np.isfinite(r)], c[np.isfinite(c)]
        if r.size and c.size:
            used.append((label, r, c))
        else:
            dropped.append(label)
    return used, dropped


def van_elteren(groups_by_stratum, *, effect_kind='difference', alpha=0.05, exact_limit=EXACT_LIMIT, B=MC_DRAWS, seed=0):
    """The stratified rank-sum test of van Elteren (1960) over replicate-level values, for a comparison whose samples come
    in strata (a registry `cohort`): the statistic is the sum over strata of the stratum's rank sum of the condition (ranks
    within the stratum) divided by (N_s + 1). p is exact by permuting the labels inside each stratum (the product of the
    strata's C(N_s, n_s) assignments, up to `exact_limit`, otherwise B seeded draws), twice the smaller tail; the floor is
    2 / that product. Unit `replicates`.

    `groups_by_stratum` is {stratum: (reference values, condition values)}. A stratum with one side empty compares nothing
    and is left out (`strata_dropped`). Two assignments or fewer over the strata used together raise TooSmallForTest.

    The effect is the weighted mean of the strata's Hodges-Lehmann shifts (differences, or of log2 values for 'log2_ratio'),
    with the weights n_ref n_cond / (N_s + 1) of the test's statistic; each stratum's shift and weight are in `strata`.
    There is no interval for the stratified test (`ci_low`, `ci_high` are None)."""
    used, dropped = _strata_sides(dict(groups_by_stratum))
    n_ref = sum(r.size for _, r, _c in used)
    n_cond = sum(c.size for _, _r, c in used)
    C = 1
    for _, r, c in used:
        C *= math.comb(r.size + c.size, c.size)
    no_test(C, f'{n_ref} vs {n_cond} in strata')
    exact = C <= exact_limit
    rng = np.random.default_rng(seed)
    observed, total, rows = 0.0, None, []
    for label, r, c in used:
        r_v, c_v = _rank_values(r, c, effect_kind)
        ranks = _sp.rankdata(np.concatenate([r_v, c_v]))
        weight = 1.0 / (ranks.size + 1)
        observed += weight * float(ranks[r.size:].sum())
        sums = weight * _rank_sums(ranks, c.size, exact, B, rng)
        total = sums if total is None else (np.add.outer(total, sums).ravel() if exact else total + sums)
        shift = float(np.median((c_v[:, None] - r_v[None, :]).ravel()))
        rows.append({'stratum': label, 'n_reference': int(r.size), 'n_condition': int(c.size), 'effect': shift,
                     'weight': r.size * c.size / (ranks.size + 1.0)})
    ntot, extra = (C, 0) if exact else (B + 1, 1)
    tol = 1e-9 * max(abs(observed), 1e-300)
    p_ge = (extra + int((total >= observed - tol).sum())) / ntot
    p_le = (extra + int((total <= observed + tol).sum())) / ntot
    effect = sum(r['weight'] * r['effect'] for r in rows) / sum(r['weight'] for r in rows)
    return {'method': 'van_elteren_exact' if exact else 'van_elteren_mc', **tails(p_ge, p_le, exact, ntot),
            'statistic': observed, 'statistic_name': 'van Elteren stratified rank sum of the condition',
            'p_floor': 2.0 / C if exact else 2.0 / (B + 1), 'effect': float(effect), 'effect_kind': effect_kind,
            'ci_low': None, 'ci_high': None, 'ci_level': None, 'ci_level_requested': 1.0 - alpha,
            'n_assignments': C if exact else None, 'n_draws': None if exact else int(B), 'seed': None if exact else int(seed),
            'unit': 'replicates', 'n': {'reference': int(n_ref), 'condition': int(n_cond)}, 'strata': rows,
            'strata_dropped': dropped}


# ------------------------------------------------------------------------------- the distance permutation (pairs)


def distance_permutation(values, labels, *, reference, condition, kind='distance', exact_limit=EXACT_LIMIT, B=MC_DRAWS,
                         seed=0):
    """The permutation test for a table that exists only for pairs of samples (SCC, retention, PC1 correlation): the
    one-factor case of distance-based permutational ANOVA (Anderson 2001). The statistic is the mean across-condition pair
    value minus the mean within-condition pair value; the test permutes the condition labels of the samples and recomputes
    it from the same table.

    `values` is a symmetric (n, n) matrix over the samples (the diagonal is ignored; NaN marks a missing pair, which is
    left out of both means). `labels` names each sample's condition; only the two named by `reference` and `condition`
    are used. `kind` is 'distance' (larger across than within means separated) or 'similarity' (smaller across than
    within). p is one-sided, towards separation: a distance table has no meaningful opposite alternative. When the two
    groups are of equal size a labelling and its complement are the same partition, so the floor is 2 / C there and 1 / C
    otherwise (`p_floor`). The effect is the statistic itself (`effect_kind` 'difference'); there is no shift model for a
    pair table, so no interval.

    n <= 2 on a side raises TooSmallForTest."""
    if kind not in ('distance', 'similarity'):
        raise ValueError("kind must be 'distance' or 'similarity'")
    mat = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] != labels.size:
        raise ValueError('values must be a square matrix with one row per label')
    keep = np.isin(labels, [reference, condition])
    mat, labels = mat[np.ix_(keep, keep)], labels[keep]
    is_cond = labels == condition
    nc, nr = int(is_cond.sum()), int((~is_cond).sum())
    if min(nr, nc) < MIN_N_FOR_TEST:
        raise TooSmallForTest(f'{nr} vs {nc}: n <= 2 on a side has no p-value; use describe_small')
    n = nr + nc
    I, J = np.triu_indices(n, 1)
    v = mat[I, J]
    ok = np.isfinite(v)
    I, J, v = I[ok], J[ok], v[ok]
    if v.size == 0:
        raise ValueError('values: no finite pair')

    def stat(member):                                  # member: (K, n) bool, True = in the condition label
        across = member[:, I] != member[:, J]
        a_n, w_n = across.sum(axis=1), (~across).sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out = (across * v).sum(axis=1) / a_n - ((~across) * v).sum(axis=1) / w_n
        return out

    observed = float(stat(is_cond[None, :])[0])
    C = math.comb(n, nc)
    exact = C <= exact_limit
    tol = 1e-9 * max(float(np.ptp(v)), 1e-300)
    cmp = (lambda s: s >= observed - tol) if kind == 'distance' else (lambda s: s <= observed + tol)
    count = 0
    if exact:
        for idx in _assignments(n, nc):
            member = np.zeros((idx.shape[0], n), dtype=bool)
            np.put_along_axis(member, idx.astype(np.intp), True, axis=1)
            count += int(np.nansum(cmp(stat(member))))
        p = count / C
        floor = (2 if nr == nc else 1) / C
    else:
        rng = np.random.default_rng(seed)
        member = np.zeros((B, n), dtype=bool)
        np.put_along_axis(member, np.argsort(rng.random((B, n)), axis=1)[:, :nc], True, axis=1)
        count = int(np.nansum(cmp(stat(member))))
        p = (1 + count) / (1 + B)
        floor = 1.0 / (B + 1)
    return {'method': 'distance_permutation_exact' if exact else 'distance_permutation_mc', 'exact': exact,
            'statistic': observed, 'statistic_name': 'mean across - mean within', 'p': float(p), 'p_floor': float(floor),
            'effect': observed, 'effect_kind': 'difference', 'ci_low': None, 'ci_high': None, 'ci_level': None,
            'kind': kind, 'alternative': 'across larger than within' if kind == 'distance' else 'across smaller than within',
            'n_assignments': C if exact else None, 'n_draws': None if exact else int(B), 'seed': None if exact else int(seed),
            'unit': 'replicates (through a table of sample pairs)', 'n': {'reference': nr, 'condition': nc},
            'n_pairs': int(v.size)}


# ------------------------------------------------------------------------------------------------------ sign flip

def partially_paired_permutation(reference, condition, pairs, *, strata, unit='units', effect_kind='difference',
                                 exact_limit=EXACT_LIMIT, B=MC_DRAWS, seed=0):
    """Restricted randomization of paired blocks and unmatched units (Ernst 2004; Good 2005).

    Pairs index reference and condition units. Fix the observed cohort counts for unmatched units and the orientation
    counts of matched units with the same stratum transition. The effect is the weighted mean of within-stratum mean
    differences, with weights n_ref * n_cond / n_total, on log2 values for a log2 ratio. The two-sided p counts absolute
    deviations from the conditional randomization mean at least as large as observed; the one-sided p-values (`tails`)
    count the signed deviations at or beyond it on each side. Above the exact limit, use B draws with the plus-one
    correction.
    """
    ref, cond = np.asarray(reference, dtype=float), np.asarray(condition, dtype=float)
    if not np.isfinite(ref).all() or not np.isfinite(cond).all():
        raise ValueError('restricted permutation needs finite unit values')
    if effect_kind == 'log2_ratio':
        if (ref <= 0).any() or (cond <= 0).any():
            raise ValueError('a log2 ratio needs positive values')
        ref, cond = np.log2(ref), np.log2(cond)
    ref_labels, cond_labels = strata
    used, _ = _strata_sides(_strata_groups(ref, cond, strata))
    weights = [r.size * c.size / (r.size + c.size) for _, r, c in used]
    effect = float(np.average([c.mean() - r.mean() for _, r, c in used], weights=weights)) if weights else None

    # Each component contributes a fixed-size subset sum to the treated total. For opposite cross-stratum orientations,
    # choosing the observed number of canonical orientations keeps the matched cohort counts fixed.
    transitions = [tuple(sorted(((ref_labels[i], 1), (cond_labels[j], -1))))
                   if ref_labels[i] != cond_labels[j] else () for i, j in pairs]
    components = [(ref[i:i + 1], cond[j:j + 1]) for (i, j), transition in zip(pairs, transitions) if not transition]
    changes = np.array([ref[i] - cond[j] for i, j in pairs])
    for indices, observed, _ in _cross_stratum_swaps(transitions):
        changes_in_group = np.where(observed, -changes[list(indices)], changes[list(indices)])
        components.append((changes_in_group[~observed], changes_in_group[observed]))

    matched_ref, matched_cond = map(set, zip(*pairs))
    unmatched = _strata_groups(
        [v for i, v in enumerate(ref) if i not in matched_ref],
        [v for j, v in enumerate(cond) if j not in matched_cond],
        ([k for i, k in enumerate(ref_labels) if i not in matched_ref],
         [k for j, k in enumerate(cond_labels) if j not in matched_cond]),
    )
    components.extend((r, c) for _, r, c in _strata_sides(unmatched)[0])
    total = math.prod(math.comb(r.size + c.size, c.size) for r, c in components)
    exact = total <= exact_limit
    draws = int(B)
    assignments = total if exact else draws + 1
    result = {'method': 'partially_paired_permutation', 'unit': f'{unit} with matched pairs', 'effect': effect,
              'n': {'reference': ref.size, 'condition': cond.size}}
    floor = min(1.0, 2 / assignments) if exact else 1 / assignments
    if not weights or (exact and total <= 2):
        return {**result, 'method': 'describe_small', 'p': None, 'p_floor': floor}

    rng = np.random.default_rng(seed)
    distribution, observed_total = np.zeros(1 if exact else draws), 0.0
    for r, c in components:
        expected = (r.sum() + c.sum()) * c.size / (r.size + c.size)
        observed_total += c.sum() - expected
        if not r.size or not c.size:
            continue
        from_ref, from_cond, _ = _subset_sums(r, c, exact, draws, rng)
        scores = from_ref + from_cond - expected
        distribution = np.add.outer(distribution, scores).ravel() if exact else distribution + scores
    deviations = np.abs(distribution)
    max_deviation = float(deviations.max(initial=0.0))
    tol = 1e-9 * max(max_deviation, abs(observed_total), 1e-300)
    extreme = int((deviations >= abs(observed_total) - tol).sum())
    if exact:
        floor = int((deviations >= max_deviation - tol).sum()) / assignments
    one = tails((int(not exact) + int((distribution >= observed_total - tol).sum())) / assignments,
                (int(not exact) + int((distribution <= observed_total + tol).sum())) / assignments, exact, assignments)
    return {**result, **one, 'p': (extreme + int(not exact)) / assignments, 'p_floor': floor, 'statistic': effect,
            'n_assignments': total if exact else None, 'n_draws': None if exact else draws,
            'seed': None if exact else int(seed)}


def _cross_stratum_swaps(transitions):
    """(unit indices, observation, count) for each pattern of stratum changes from flipping one unit.

    Within each pattern, choose as many positive orientations as observed. Opposite transitions can then swap
    together while preserving the observed condition counts in each stratum. A zero transition flips freely.
    """
    groups = {}
    for i, transition in enumerate(transitions):
        if not transition:
            continue
        reverse = tuple((label, -change) for label, change in transition)
        key = min(transition, reverse)
        groups.setdefault(key, []).append((i, transition == key))
    return [(tuple(indices), np.array(observed), sum(observed))
            for indices, observed in (zip(*group) for group in groups.values())]


def sign_flip_floor_for_strata(transitions):
    """Exact floor with the observed orientation count fixed in each stratum-transition group."""
    groups = _cross_stratum_swaps(transitions)
    free = len(transitions) - sum(len(indices) for indices, _, _ in groups)
    assignments = 2 ** free * math.prod(math.comb(len(indices), count) for indices, _, count in groups)
    return min(1.0, 2 / assignments)


def sign_flip(treated=None, control=None, *, differences=None, transitions=None, effect_kind='difference',
              alpha=0.05, B=MC_DRAWS, seed=0):
    """The paired test: per-pair differences d_i (treated minus its own control, or the log2 ratio), and an exact
    sign-flip test over all 2**n sign vectors (Fisher 1935). Two-sided, floor 2 / 2**n. n above EXACT_SIGN_FLIP_PAIRS
    uses B seeded random sign vectors. With `transitions`, a unit's signed changes in stratum counts restrict the
    randomization to the observed condition counts within each stratum-transition group.

    Pass `treated` and `control` (equal length), or `differences` directly. The effect is the mean of d. The interval
    inverts the test for a shift: its bounds are subset means of d (the m-th smallest and largest), at the achieved level
    1 - 2m / 2**n (`ci_level`). For n = 4 that is [min d, max d] at 87.5 %. One pair raises TooSmallForTest (no_test)."""
    if differences is None:
        t, c = np.asarray(treated, dtype=float).ravel(), np.asarray(control, dtype=float).ravel()
        if t.size != c.size:
            raise ValueError('treated and control need one value per pair')
        if effect_kind == 'log2_ratio':
            if (t <= 0).any() or (c <= 0).any():
                raise ValueError('a log2 ratio needs positive values')
            d = np.log2(t / c)
        elif effect_kind == 'difference':
            d = t - c
        else:
            raise ValueError("effect_kind must be 'difference' or 'log2_ratio'")
    else:
        d = np.asarray(differences, dtype=float).ravel()
    finite = np.isfinite(d)
    if transitions is not None and len(transitions) != len(d):
        raise ValueError('sign_flip needs one stratum transition per difference')
    groups = _cross_stratum_swaps([t for t, keep in zip(transitions, finite) if keep]) if transitions is not None else []
    d = d[finite]
    n = d.size
    no_test(2 ** n, f'{n} pairs')
    exact = n <= EXACT_SIGN_FLIP_PAIRS
    if exact:
        flips = np.arange(2 ** n, dtype=np.int64)
        member = ((flips[:, None] >> np.arange(n)) & 1).astype(bool)          # True = the sign of d_i is flipped
        if groups:
            allowed = np.ones(len(member), dtype=bool)
            for indices, observed, count in groups:
                allowed &= (member[:, indices] ^ observed).sum(axis=1) == count
            member = member[allowed]
        ntot, extra = len(member), 0
    else:
        rng = np.random.default_rng(seed)
        # library choice [A478]
        member = rng.random((B, n)) < 0.5
        for indices, observed, count in groups:
            selected = np.zeros((B, len(indices)), dtype=bool)
            if count:
                chosen = np.argpartition(rng.random(selected.shape), count - 1, axis=1)[:, :count]
                np.put_along_axis(selected, chosen, True, axis=1)
            member[:, indices] = selected ^ observed
        ntot, extra = B + 1, 1
    subset_sum = member.astype(float) @ d
    size = member.sum(axis=1)
    total = float(d.sum())
    signed = total - 2.0 * subset_sum                  # the sum of the signed values of each sign vector
    tol = 1e-9 * max(float(np.abs(d).sum()), 1e-300)
    p_ge = (extra + int((signed >= total - tol).sum())) / ntot
    p_le = (extra + int((signed <= total + tol).sum())) / ntot
    nonempty = size > 0
    crossing = subset_sum[nonempty] / size[nonempty]    # the shift at which a flipped subset ties the observed sum
    q0 = extra + int((~nonempty).sum())
    m = max(1, int(math.floor(alpha * ntot / 2)))
    need = m - q0 + 1
    low = high = None
    if 1 <= need <= crossing.size:
        srt = np.sort(crossing)
        low, high = float(srt[need - 1]), float(srt[crossing.size - need])
    effect = float(d.mean())
    return {'method': 'sign_flip_exact' if exact else 'sign_flip_mc', **tails(p_ge, p_le, exact, ntot), 'statistic': total,
            'statistic_name': 'sum of the per-pair differences',
            'p_floor': min(1.0, 2.0 / ntot),
            'effect': effect, 'effect_kind': effect_kind, 'ci_low': low, 'ci_high': high,
            'ci_level': 1.0 - 2.0 * m / ntot if ntot > 1 else None, 'ci_level_requested': 1.0 - alpha,
            'ci_method': 'test inversion' + ('' if exact else ', Monte Carlo'),
            'n_assignments': ntot if exact else None, 'n_draws': None if exact else int(B),
            'seed': None if exact else int(seed), 'unit': 'sample pairs', 'n': {'pairs': int(n)}}


# ----------------------------------------------------------------------------------------------------- trend tests


def _direction(direction):
    if direction not in ('increasing', 'decreasing'):
        raise ValueError("direction must be 'increasing' or 'decreasing' (declared before the test)")
    return direction == 'increasing'


def _tail_p(count_ge, count_le, increasing, ntot, extra):
    return (extra + (count_ge if increasing else count_le)) / ntot


def _label_assignments(sizes):
    """Every distinct arrangement of group labels 0..k-1 (sizes[g] of label g) over N positions, as int8 arrays."""
    N = sum(sizes)

    def rec(free, g):
        if g == len(sizes) - 1:
            yield {p: g for p in free}
            return
        for chosen in itertools.combinations(free, sizes[g]):
            rest = [p for p in free if p not in set(chosen)]
            for tail in rec(rest, g + 1):
                out = dict(tail)
                out.update({p: g for p in chosen})
                yield out

    for assign in rec(list(range(N)), 0):
        yield np.fromiter((assign[i] for i in range(N)), dtype=np.int8, count=N)


def jonckheere_terpstra(groups, *, direction, exact_limit=EXACT_TREND_LIMIT, B=MC_DRAWS, seed=0):
    """The Jonckheere-Terpstra trend test over ordered groups of replicates (one list of values per time point, in time
    order), exact by permuting the pooled values over the group labels (Jonckheere 1954; Terpstra 1952). One-sided, in the
    declared `direction`. The statistic is the sum over group pairs i < j of the pairs with the later value larger
    (ties half). There are N! / prod(n_i!) arrangements and the floor is 1 / that: three time points of two replicates
    give 90 arrangements (floor 0.011), four give 2,520 (4.0e-4). Above `exact_limit` there are B seeded draws. The effect
    is Kendall's tau-b between the time index and the value (`effect_kind` 'tau')."""
    inc = _direction(direction)
    arrs = [_finite(g, f'group {i}') for i, g in enumerate(groups)]
    if len(arrs) < 3:
        raise ValueError('a trend needs at least three ordered groups')
    sizes = [a.size for a in arrs]
    vals = np.concatenate(arrs)
    N = vals.size
    lab0 = np.repeat(np.arange(len(arrs), dtype=np.int8), sizes)
    # M2[a, b] = 2 * (v_a < v_b) + (v_a == v_b): twice the credit of position pair (a, b) when label_a < label_b
    M2 = 2 * (vals[:, None] < vals[None, :]).astype(np.int64) + (vals[:, None] == vals[None, :]).astype(np.int64)
    np.fill_diagonal(M2, 0)

    def jt2(labs):
        cmp = labs[:, :, None] < labs[:, None, :]
        return np.einsum('kab,ab->k', cmp, M2)

    obs = int(jt2(lab0[None, :])[0])
    total = math.factorial(N)
    for s in sizes:
        total //= math.factorial(s)
    exact = total <= exact_limit
    ge = le = 0
    if exact:
        gen = _label_assignments(sizes)
        while True:
            block = list(itertools.islice(gen, 4000))
            if not block:
                break
            t = jt2(np.array(block))
            ge += int((t >= obs).sum())
            le += int((t <= obs).sum())
        ntot, extra = total, 0
    else:
        rng = np.random.default_rng(seed)
        for start in range(0, B, 2000):
            k = min(2000, B - start)
            labs = np.stack([rng.permutation(lab0) for _ in range(k)])
            t = jt2(labs)
            ge += int((t >= obs).sum())
            le += int((t <= obs).sum())
        ntot, extra = B + 1, 1
    tau = _sp.kendalltau(lab0, vals, variant='b').statistic
    return {'method': 'jonckheere_exact' if exact else 'jonckheere_mc', 'exact': exact, 'statistic': obs / 2.0,
            'statistic_name': 'Jonckheere-Terpstra J', 'direction': direction,
            'p': float(_tail_p(ge, le, inc, ntot, extra)), 'p_floor': 1.0 / total if exact else 1.0 / (B + 1),
            'effect': None if np.isnan(tau) else float(tau), 'effect_kind': 'tau',
            'n_assignments': total if exact else None, 'n_draws': None if exact else int(B),
            'seed': None if exact else int(seed), 'unit': 'replicates', 'n': {f'group_{i}': s for i, s in enumerate(sizes)}}


def page(values, *, direction):
    """Page's L trend test for the same subjects measured at every time point: `values` is (subjects, time points), the
    time points in order. Exact, by permuting each subject's values over the time points (Page 1963); the distribution is
    built by convolving the subjects, so it needs no draws and no limit. L is the sum over time points of (time index) x
    (sum of within-subject ranks, ties as mid-ranks). One-sided in the declared `direction`. Floor 1 / (k!)**n for n
    subjects and k time points (the untied case). The effect is the mean within-subject Spearman rho with the time index
    (`effect_kind` 'rho'; subjects with constant values are left out of it)."""
    inc = _direction(direction)
    mat = np.asarray(values, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 3:
        raise ValueError('page needs a (subjects, time points) matrix with at least three time points')
    if not np.isfinite(mat).all():
        raise ValueError('page needs every subject at every time point (no missing value)')
    n, k = mat.shape
    if n < MIN_N_FOR_TEST:
        raise TooSmallForTest(f'{n} subjects: n <= 2 has no p-value; use describe_small')
    if k > 8:
        raise ValueError('page enumerates the k! orderings of a subject; k > 8 is not supported')
    ranks = np.apply_along_axis(_sp.rankdata, 1, mat)
    weights = np.arange(1, k + 1, dtype=float)
    perms = np.array(list(itertools.permutations(range(k))), dtype=np.intp)       # (k!, k)
    dist = Counter({0: 1})
    for i in range(n):
        per = 2.0 * (ranks[i][perms] @ weights)                                    # twice L_i for every ordering
        local = Counter(np.rint(per).astype(np.int64).tolist())
        new = Counter()
        for a, ca in dist.items():
            for b, cb in local.items():
                new[a + b] += ca * cb
        dist = new
    total = math.factorial(k) ** n
    obs = int(round(2.0 * float((ranks @ weights).sum())))
    ge = sum(c for v, c in dist.items() if v >= obs)
    le = sum(c for v, c in dist.items() if v <= obs)
    rho = [_sp.spearmanr(weights, mat[i]).statistic for i in range(n) if np.ptp(mat[i]) > 0]
    return {'method': 'page_exact', 'exact': True, 'statistic': obs / 2.0, 'statistic_name': "Page's L",
            'direction': direction, 'p': float(_tail_p(ge, le, inc, total, 0)), 'p_floor': 1.0 / total,
            'effect': float(np.mean(rho)) if rho else None, 'effect_kind': 'rho', 'n_assignments': total,
            'unit': 'subjects', 'n': {'subjects': int(n), 'time_points': int(k)}}


def kendall_trend(values, *, direction, B=MC_DRAWS, seed=0):
    """Kendall's tau of a value against its time order, for one sample per time point: exact over the k! orderings of the
    values (Mann 1945), one-sided in the declared `direction`. Floors: 0.17 (k = 3), 0.042 (k = 4), 0.0083 (k = 5). Above
    k = 9 there are B seeded draws. The statistic is S = concordant - discordant pairs; the effect is tau-b."""
    inc = _direction(direction)
    v = _finite(values, 'values')
    k = v.size
    if k < 3:
        raise ValueError('a trend needs at least three time points')

    def s_of(perm_values):                                   # (K, k) -> S for each row
        out = np.zeros(perm_values.shape[0], dtype=np.int64)
        for a in range(k - 1):
            out += np.sign(perm_values[:, a + 1:] - perm_values[:, [a]]).sum(axis=1).astype(np.int64)
        return out

    obs = int(s_of(v[None, :])[0])
    exact = k <= EXACT_KENDALL_POINTS
    if exact:
        perms = np.array(list(itertools.permutations(range(k))), dtype=np.intp)
        t = s_of(v[perms])
        ntot, extra = perms.shape[0], 0
    else:
        rng = np.random.default_rng(seed)
        t = s_of(v[np.argsort(rng.random((B, k)), axis=1)])
        ntot, extra = B + 1, 1
    ge, le = int((t >= obs).sum()), int((t <= obs).sum())
    tau = _sp.kendalltau(np.arange(k), v, variant='b').statistic
    return {'method': 'kendall_exact' if exact else 'kendall_mc', 'exact': exact, 'statistic': float(obs),
            'statistic_name': 'S = concordant - discordant', 'direction': direction,
            'p': float(_tail_p(ge, le, inc, ntot, extra)),
            'p_floor': 1.0 / math.factorial(k) if exact else 1.0 / (B + 1),
            'effect': None if np.isnan(tau) else float(tau), 'effect_kind': 'tau',
            'n_assignments': ntot if exact else None, 'n_draws': None if exact else int(B),
            'seed': None if exact else int(seed), 'unit': 'time points (one sample each)', 'n': {'time_points': int(k)}}


# --------------------------------------------------------------------------------------------------------- BH


def bh(p, *, alpha=0.05, floors=None):
    """Benjamini-Hochberg over one family of p-values (Benjamini & Hochberg 1995). The caller decides what the family is.

    Returns the adjusted `q` (monotone in p, at most 1), `reject` (q <= alpha) and the family size `m`. A NaN p stays NaN
    and is not counted in m. With `floors` (one per p, None or NaN where none applies), each row also gets
    `p_floor_above_alpha` (its floor is above alpha), and the family gets `family_cannot_pass` when every floor is above
    alpha / m: arithmetic facts about the design, printed instead of a verdict (DESIGN §2.3)."""
    p = np.asarray(p, dtype=float).ravel()
    finite = np.isfinite(p)
    m = int(finite.sum())
    q = np.full(p.size, np.nan)
    if m:
        order = np.argsort(p[finite], kind='stable')
        ranked = p[finite][order] * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(m)
        out[order] = np.minimum(adj, 1.0)
        q[finite] = out
    res = {'method': 'benjamini_hochberg', 'alpha': float(alpha), 'm': m, 'q': [None if np.isnan(x) else float(x) for x in q],
           'reject': [bool(x <= alpha) if np.isfinite(x) else False for x in q]}
    if floors is not None:
        fl = np.asarray([np.nan if f is None else f for f in floors], dtype=float).ravel()
        if fl.size != p.size:
            raise ValueError('floors needs one entry per p-value')
        res['p_floor_above_alpha'] = [bool(f > alpha) if np.isfinite(f) else False for f in fl]
        known = fl[finite & np.isfinite(fl)]
        res['family_cannot_pass'] = bool(m and known.size == m and (known > alpha / m).all())
    return res


# ------------------------------------------------------------------- the replicate-derived null (per position)


def abundance_strata(values, n_strata=10):
    """Labels 0..n_strata-1 that cut `values` (one per position: the mean level) at its quantiles: the abundance groups of
    the replicate-null (Tanizawa/Kakui 2017). Equal values stay together."""
    v = np.asarray(values, dtype=float)
    cuts = np.unique(np.quantile(v[np.isfinite(v)], np.linspace(0, 1, n_strata + 1)[1:-1]))
    return np.searchsorted(cuts, v, side='right').astype(int)


def replicate_null_positions(reference, condition, *, effect_kind='difference', strata=None, alpha=0.05,
                             scale_to_mean_difference=False):
    """The replicate-derived empirical null for each position, then BH over the positions (Tanizawa/Kakui 2017: replicate
    log2 ratios per abundance group, an empirical p, BH; Dixon 2012: an empirical FDR from the replicates; survey sites 5
    and 12, the named option closest to today's `replicate_noise`).

    `reference` and `condition` are (positions, replicates) matrices, one column per independent sample. The null is the
    distribution of |difference| (or |log2 ratio|) between two replicates of the *same* condition, over every position and
    every replicate pair of either condition, pooled within a stratum (`strata`: one label per position, for example from
    abundance_strata; default one stratum). Each position's observed change is the difference (or log2 ratio) of the two
    condition means. p = (1 + #{null >= |observed|}) / (1 + N_null) in its stratum, so it is never 0 and its floor is
    1 / (1 + N_null). The family for BH is every position of the call: the family choice is the caller's.

    By default the null is the replicate-pair differences as they are, as the sources compare them (no rescaling). The
    option `scale_to_mean_difference` rescales it by sqrt((1/n_ref + 1/n_cond) / 2), because a replicate pair differs by
    twice the variance of a single value and a difference of means by 1/n_ref + 1/n_cond of it. That option is a library
    choice with no source, and it is less conservative. The unit is positions; each
    position's null comes from the replicate pairs, so at least one condition needs two replicates. Positions with a
    non-finite value are left out (p NaN) and are not in the family."""
    ref = np.asarray(reference, dtype=float)
    cond = np.asarray(condition, dtype=float)
    if ref.ndim != 2 or cond.ndim != 2 or ref.shape[0] != cond.shape[0]:
        raise ValueError('reference and condition must be (positions, replicates) matrices over the same positions')
    nr, nc = ref.shape[1], cond.shape[1]
    if max(nr, nc) < 2:
        raise ValueError('a replicate-derived null needs at least two replicates in one condition; use an effect cutoff')
    if effect_kind not in ('difference', 'log2_ratio'):
        raise ValueError("effect_kind must be 'difference' or 'log2_ratio'")
    n_pos = ref.shape[0]
    strata = np.zeros(n_pos, dtype=int) if strata is None else np.asarray(strata)
    if strata.shape != (n_pos,):
        raise ValueError('strata needs one label per position')
    ok = np.isfinite(ref).all(axis=1) & np.isfinite(cond).all(axis=1)
    if effect_kind == 'log2_ratio':
        ok &= (ref > 0).all(axis=1) & (cond > 0).all(axis=1)

    def delta(a, b):
        return a - b if effect_kind == 'difference' else np.log2(a / b)

    pair_null = []
    for mat in (ref, cond):
        for i, j in itertools.combinations(range(mat.shape[1]), 2):
            pair_null.append(np.abs(delta(mat[:, i], mat[:, j])))
    scale = math.sqrt((1.0 / nr + 1.0 / nc) / 2.0) if scale_to_mean_difference else 1.0
    pair_null = np.vstack(pair_null) * scale                               # (pairs, positions)
    with np.errstate(invalid='ignore', divide='ignore'):
        effect = delta(cond.mean(axis=1), ref.mean(axis=1))
    p = np.full(n_pos, np.nan)
    n_null = {}
    for s in np.unique(strata[ok]):
        members = ok & (strata == s)
        null = np.sort(pair_null[:, members].ravel())
        n_null[str(s)] = int(null.size)
        absn = np.abs(effect[members])
        ge = null.size - np.searchsorted(null, absn, side='left')           # null values >= |observed|
        p[members] = (1.0 + ge) / (1.0 + null.size)
    res = bh(p, alpha=alpha)
    return {'method': 'replicate_null_bh', 'statistic': [None if not np.isfinite(x) else float(x) for x in effect],
            'statistic_name': 'difference of condition means' if effect_kind == 'difference' else 'log2 ratio of condition means',
            'effect': [None if not np.isfinite(x) else float(x) for x in effect], 'effect_kind': effect_kind,
            'p': [None if np.isnan(x) else float(x) for x in p], 'p_floor': {s: 1.0 / (1 + n) for s, n in n_null.items()},
            'q': res['q'], 'reject': res['reject'], 'alpha': float(alpha), 'family_size': res['m'],
            'n_null': n_null, 'null_scale': scale, 'unit': 'positions',
            'n': {'reference': int(nr), 'condition': int(nc), 'positions': int(ok.sum())}}


# ------------------------------------------------------------------------------------------------- n <= 2


def describe_small(reference, condition, *, effect_kind='difference'):
    """What to deliver instead of a test where the design has none (one unit a side, `no_test`), or for a description
    beside one: each sample's value, each group's range, the effect on the measure's scale, and mechanical flags. No p,
    no q and no interval is ever returned.

    Flags (descriptions, not verdicts):
      outside_replicate_range  the two ranges do not overlap (with one sample on a side, the single value lies outside the
                               other side's range)
      within_replicate_range   the ranges overlap
      single_sample_side       a side has one sample: its variation is not observed. With one sample on both sides there
                               is no replicate range and neither range flag is given
      n_too_small_for_test     always (this design gives no p; the design floor is in `floor`)
    `floor` is the two-sided floor 2 / C(n1 + n2, n1) the data could not have gone below (it is a fact about the design,
    not a p)."""
    ref = _finite(reference, 'reference')
    cond = _finite(condition, 'condition')
    flags = []
    if ref.size == 1 or cond.size == 1:
        flags.append('single_sample_side')
    if ref.size > 1 or cond.size > 1:
        lo_r, hi_r, lo_c, hi_c = ref.min(), ref.max(), cond.min(), cond.max()
        disjoint = hi_r < lo_c or hi_c < lo_r
        flags.append('outside_replicate_range' if disjoint else 'within_replicate_range')
    flags.append('n_too_small_for_test')
    return {'method': 'describe_small', 'reference_values': [float(x) for x in ref], 'condition_values': [float(x) for x in cond],
            'reference_range': [float(ref.min()), float(ref.max())], 'condition_range': [float(cond.min()), float(cond.max())],
            'effect': _effect(cond.mean(), ref.mean(), effect_kind), 'effect_kind': effect_kind, 'flags': flags,
            'floor': exact_floor(ref.size, cond.size), 'unit': 'replicates',
            'n': {'reference': int(ref.size), 'condition': int(cond.size)}}


# ------------------------------------------------------------------------------------- chromosome-block intervals

BLOCK_DRAWS = 1000                    # as core hicrun.blocks and boundary_consensus: 1000 draws, seed 0, 95 % percentile
BLOCK_SEED = 0
BLOCK_FEWEST = 3                      # fewer blocks holding loci: no interval (replicates_are_the_unit)


def block_weights(n, draws=BLOCK_DRAWS, seed=BLOCK_SEED):
    """(draws, n) multiplicities: in each draw, n blocks drawn with replacement from n (seeded numpy generator)."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(draws, n))
    w = np.zeros((draws, n), dtype=np.int64)
    np.add.at(w, (np.repeat(np.arange(draws), n), picks.ravel()), 1)
    return w


def block_interval(sums, statistic, *, draws=BLOCK_DRAWS, seed=BLOCK_SEED, level=0.95, blocks=None):
    """A percentile interval of a statistic of summed quantities, the blocks of the genome resampled.

    Loci on one chromosome are not independent (they share domains, anchors, a compartment, the map's balancing), so
    the unit drawn is the block: the cluster bootstrap of Davison & Hinkley 1997 §3.8 with chromosomes as clusters (the
    ENCODE Genome Structure Correction kind, Bickel et al. 2010; core hicrun.blocks draws the same way).

    sums: (blocks, k) array of additive per-block quantities (e.g. the summed observed and expected of every map over
    the loci of each chromosome); statistic: a function of a (draws, k) array of totals returning (draws,) values,
    vectorised over rows (it is also called on the (1, k) observed totals for the estimate). In each of `draws` draws
    the blocks are drawn with replacement, every block entering its sums with its multiplicity.

    Returns {estimate, low, high, level, n_blocks, draws, seed, n_finite, method}; low and high are None when fewer
    than BLOCK_FEWEST blocks hold loci (a row of sums not all zero) or fewer than half the draws give a finite value."""
    S = np.asarray(sums, dtype=float)
    if S.ndim != 2:
        raise ValueError('sums must be a (blocks, k) array')
    held = ~np.all(S == 0, axis=1)
    S = S[held]
    names = [b for b, h in zip(blocks, held) if h] if blocks is not None else None
    estimate = float(np.asarray(statistic(S.sum(axis=0)[None, :]), dtype=float).ravel()[0]) if len(S) else float('nan')
    out = {'estimate': estimate, 'low': None, 'high': None, 'level': level, 'n_blocks': int(len(S)), 'draws': int(draws),
           'seed': int(seed), 'n_finite': 0,
           'method': 'chromosome-block bootstrap (percentile; blocks drawn with replacement, Davison & Hinkley 1997 §3.8)'}
    if names is not None:
        out['blocks'] = names
    if len(S) < BLOCK_FEWEST:
        return out
    with np.errstate(invalid='ignore', divide='ignore'):
        values = np.asarray(statistic(block_weights(len(S), draws, seed) @ S), dtype=float).ravel()
    finite = values[np.isfinite(values)]
    out['n_finite'] = int(finite.size)
    if finite.size < 0.5 * draws:
        return out
    tail = (1 - level) / 2
    out['low'], out['high'] = (float(x) for x in np.quantile(finite, [tail, 1 - tail]))
    return out


# ------------------------------------------------------------------------------- runs along the genome (new, 12-01)

RUN_DRAWS = 200                       # shuffles of a run null; seed 0, 95th percentile


def best_run(values):
    """The largest sum of consecutive values above 0 (0 when none is); a value that is not above 0 (or NaN) ends a run."""
    best = cur = 0.0
    for v in values:
        cur = cur + float(v) if v > 0 else 0.0
        best = max(best, cur)
    return best


def correlation_length(series, max_lag=50):
    """The first lag k at which the lag-k autocorrelation of the series, pooled over them (each centred on its own mean,
    pairs taken within one series only, NaN pairs left out), is 0 or below: the distance, in steps, beyond which
    neighbouring values no longer move together. 1 when lag 1 already is; max_lag when none is up to it."""
    for k in range(1, max_lag + 1):
        num = den = 0.0
        for s in series:
            x = np.asarray(s, dtype=float)
            x = x - np.nanmean(x) if np.isfinite(x).any() else x
            if len(x) > k:
                a, b = x[:-k], x[k:]
                ok = np.isfinite(a) & np.isfinite(b)
                num += float(np.sum(a[ok] * b[ok]))
            ok0 = np.isfinite(x)
            den += float(np.sum(x[ok0] ** 2))
        if den == 0 or num / den <= 0:
            return k
    return max_lag


def integrated_correlation_length(series, max_lag=50):
    """1 + 2 (rho_1 + ... + rho_K): the integrated autocorrelation time of the series, rho_k their lag-k autocorrelation
    pooled as in `correlation_length` (each series centred on its own mean, pairs within one series, NaN pairs left
    out), K the last lag before the first rho_k at or below 0 (Geyer 1992's initial positive sequence; max_lag at
    most). The number of consecutive values that carry as much as one independent value: 1 when neighbours do not move
    together, (1 + phi) / (1 - phi) for a first-order autoregression with coefficient phi. It sums every positive lag
    rather than reading where the autocorrelation first crosses 0, so a noisy lag near 0 moves it little. A float."""
    xs = []
    for s in series:
        x = np.asarray(s, dtype=float)
        xs.append(x - np.nanmean(x) if np.isfinite(x).any() else x)
    den = float(sum(np.sum(x[np.isfinite(x)] ** 2) for x in xs))
    if den == 0:
        return 1.0
    total = 0.0
    for k in range(1, max_lag + 1):
        num = 0.0
        for x in xs:
            if len(x) > k:
                a, b = x[:-k], x[k:]
                ok = np.isfinite(a) & np.isfinite(b)
                num += float(np.sum(a[ok] * b[ok]))
        rho = num / den
        if rho <= 0:
            break
        total += rho
    return 1.0 + 2.0 * total


def block_shuffle_max_run(series, block, *, draws=RUN_DRAWS, seed=0, level=0.95):
    """A null of the best run along the genome that keeps neighbours together: each series (one chromosome's values in
    order) is cut into consecutive blocks of `block` values (the last one shorter), the blocks are put in a random order
    within their series, and the best run (`best_run`) over all series is kept; repeated `draws` times (seeded numpy
    generator). block=1 shuffles single values. The moving-block idea of Künsch 1989 applied as a permutation: a run that
    beats it is longer or higher than neighbouring values moving together make by chance.

    Returns {cut (the `level` quantile of the draws' best runs), block, draws, seed, level, method}."""
    rng = np.random.default_rng(seed)
    cut_up = [[np.asarray(s, dtype=float)[i:i + block] for i in range(0, len(s), max(1, int(block)))] for s in series]
    best = []
    for _ in range(draws):
        top = 0.0
        for parts in cut_up:
            if parts:
                order = rng.permutation(len(parts))
                top = max(top, best_run(np.concatenate([parts[i] for i in order])))
        best.append(top)
    return {'cut': float(np.quantile(best, level)) if best else float('nan'), 'block': int(block), 'draws': int(draws),
            'seed': int(seed), 'level': level,
            'method': f'best run with blocks of {int(block)} consecutive values shuffled within each series'}

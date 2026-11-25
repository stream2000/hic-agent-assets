"""Measurement verb: is a condition's difference from the reference beyond replicate-to-replicate variation?

Reads any table of sample pairs (sample_a, sample_b, a value per pair; conditions from condition_a / condition_b
or, for within-condition tables, condition). For each non-reference condition C it takes three sets of pairs:

- within the reference: both samples in the reference condition;
- within C: both samples in C (left out with within=reference);
- across: one sample in the reference, the other in C (for directional tables, a in the reference and b in C;
  with orientation=condition_to_reference, a in C and b in the reference: e.g. how many of C's own boundaries
  the reference replicates also call, the reverse reading of the same retention table).

Every pair is replicate against replicate, so the three sets are on the same scale; nothing is compared with a
pool that contains the sample itself. The verdict is one fixed rule: `beyond_replicate_variation` when every
across pair is further apart than every within pair (for a distance: across min > within max; for a similarity:
across max < within min), `within_replicate_variation` otherwise, `not_evaluable` when a within set or the across
set is empty otherwise. With two replicates per condition this is descriptive, not a test.

A condition with a single sample has no within pair of its own. The numbers are given as usual and the verdict is
not withheld: when the other side has replicate pairs (within=both, one of the two conditions single), the verdict
is judged against those pairs alone and `evidence` says it is weak (that condition's own replicate variation is not
seen; coach 11-15: requiring two replicates pushed agents to pool samples of unknown origin as replicates). When no
side the judgment uses has a within pair (within=reference and one reference sample; within=both and both single),
there is no threshold: the verdict is `no_replicates`, the across values are given where the pair exists, and
`evidence` says why it is weak. With within=reference the compared condition's own pairs are not the threshold, but a
single sample of it is still weak evidence (one sample's difference from the controls, its own variation not seen):
`evidence` says so whenever a condition has one sample, counted from the sample columns (from its within rows when
the table has none), whichever within the judgment uses. `evidence` is empty when every side has replicates.
Whenever a side has one sample (`single_sides` names it; split halves or not) the strength is at most `weak`, never
`clear`: a clear change on weak evidence contradicts itself.

Split-half noise ruler (input `halves`; operator split_half; template parameter split_half_samples). One interface
for every family:
- When: a condition with a single sample in its selected group. split_half_samples defaults to those samples
  (dataset.single_samples) that a verdict of the plan reads the halves of (compiler.halves_read: the verdict's
  reference, and with within=both every condition it compares); [] leaves the split out and the verdicts are as
  before (no_replicates on that side).
- Where the split is made: the sample's raw contact counts at the run's bin size, before any measure. Each pixel's
  count n goes k ~ Binomial(n, 1/2) to half 1 and n - k to half 2, cis and trans; each half is balanced with the
  settings the source's weight column records (split_half). This is the sample's read pairs split at random, as the
  ENCODE pseudoreplicates split one replicate's reads (Landt et al. 2012 Genome Res 22:1813), written as binomial
  thinning of counts (Neufeld, Dharamshi, Gao & Witten 2024 JMLR 25:57).
- How many times: once, into two complementary halves (no contact is in both). It is not repeated over seeds.
- Seed: split_half `seed` (default 0, the same for both halves); the draw is numpy default_rng((seed, chunk start))
  over chunks of `chunksize` pixels, so the same seed and chunk size give the same halves.
- Which difference: the family runs once more on the halves (its steps as on the full matrices, with the switches
  of the equal-depth block). Each verdict reads, in the measure's own pair table and its own `value` column (what it
  reads for the real pairs), the one row whose sample_a and sample_b are the two halves of one sample
  (<sample>~half1 and <sample>~half2, the same identity columns as the judged group). The halves' other rows are not
  read. That distance (or similarity) is the condition's within set, and the threshold is taken as usual (the
  largest within distance, the smallest within similarity).
- Where it applies: only to a side with no within pair of its own (or both sides: Rao, every condition one sample),
  only at full depth (branch main; a group with depth seeds takes no halves, the halves are full-depth maps). With
  no across value the row stays no_replicates. The strength's `noise` reads the half pair only when there are fewer
  than two replicate pairs: a half pair is not a replicate pair of the same scale.
- What it means: the halves have half the depth, so their difference is the counting noise at half depth (at least
  the full-depth counting noise), and it does not see the variation between biological replicates, which is usually
  larger, often by one or two orders of magnitude. Pseudoreplicates "only reflect sampling variation, without
  biological or technical variation" and are the most reproducible pairs there are (HiCRep, Yang et al. 2017 Genome
  Res 27:1939); their scores are an upper bound of reproducibility, not a stand-in for replicates (Yardimci et al.
  2019 Genome Biol 20:57). So when the threshold reads no real replicate pair (every side it reads a single sample),
  the verdict says what was exceeded: `beyond_split_half_noise` / `within_split_half_noise`, not replicate variation,
  and its strength is at most `weak` (never `clear`; `marginal` when the margin is below the noise, `not_clear`
  within). When a real replicate pair is in the threshold (the other side has replicates) the verdict and strength
  are those of the replicate rule, except that a clear one is weak: the single side's own biological variation is
  still not seen (as for every single-sample condition, below), and `split_sides` names the side judged on split
  halves only. With real replicates on every side nothing changes.
- What the card says: the numbers as usual, marked weak evidence, with the note "split halves: the noise ruler of X
  is the difference between two random halves of its sample's reads (split-half pseudoreplicates: half depth,
  counting noise only, not the variation between biological replicates)". The `evidence` column says the same.
- How a family joins: nothing in the family fragment changes (its verdicts are pair_contrast on its pair tables).
  Add the family to HALVES_FAMILIES in tools/render.py and regenerate: the template gets the halves_draw block
  (split_half for half 1 and 2 of each split_half_samples), the family included once more as `halves` on the full
  matrices and the halves, and `halves` on each verdict. The boundary, decay and compartment families have joined; the loop family joins
  when its redefinition is in the trunk.

Every row also says how clear the verdict is (`strength`), by one rule for every replicate-variation verdict:
the threshold the margin is measured against (the largest within-condition distance, or the smallest similarity) is
an extreme of a handful of replicate pairs, and moves when one more replicate pair is added. Its own variation,
`noise`, is the range of the within-condition pairs (both within sets, whatever `within` uses: they are replicate
pairs of one scale); over depth seeds, the larger of that and the spread of the seeds' margins. With fewer than two
within pairs and one seed there is no noise to read (empty): the strength then follows the verdict alone (clear /
not_clear) and the card says it is not graded. A margin whose size is below the noise could be undone by one more replicate pair
of a size already seen: `marginal` (just beyond or just within). Otherwise `clear` (beyond) or `not_clear` (within),
and `weak` for beyond split-half noise (the ruler is counting noise only, above);
`not_clear` too when not evaluable or the seeds disagree. Basis: the range of a few observations as the measure of
their spread (Tippett 1925, Biometrika 17:364; the range chart of Shewhart 1931), applied to the
threshold's own replicate pairs; no number is chosen.

Declared pairs (`pairs`: {sample: its paired control sample or a list of them}, by default the registry's
paired_control or shared batch, template parameter paired_controls; every pair_contrast step of the generated
templates takes it, so every judged measure can be paired, and a new measure wired by tools/render.py gets it too):
a condition every one of whose samples has a declared pair among the reference samples of the table is judged on
those pairs alone (paired = `paired`; `pairs` lists them): the across set is the declared pairs, the within sets and
the rule are unchanged. The verdict on every across pair stays beside it (unpaired_verdict, unpaired_margin). The
interface a pair table meets: sample_a and sample_b name the two samples of each row (without them the declared
pairs cannot be found, and `paired` says so); with each sample's own value (OWN_VALUES: value_a/value_b, or
level_median_depth/median_depth_b; a row whose a_measured column is false has none and gives no paired change), paired_change is each pair's signed change (condition sample minus its control),
paired_log2_ratio its log2 ratio (both positive) and paired_direction whether the changes all point one way (all
up / all down / mixed): the columns the old overview gave per sample against its paired control
(difference_vs_paired, log2_ratio_vs_paired), now beside a verdict. A condition with a declared pair for only some
samples is judged on every across pair, and paired says which samples have none. Basis: comparing each treated
sample with the control of its own batch removes the batch from the cross-condition difference (the paired design,
batch as a blocking factor: Lun & Smyth 2015 BMC Bioinformatics 16:258, diffHic; measures/batch_pairing.yaml); a
cross-batch across pair carries the batch difference too.

How the pairs were made (`pair_by`, template parameter pair_by): `registry` (default) for pairs the registry states
(paired_control, shared batch) or the caller gives; `replicate` for pairs made from the registered replicate numbers
(each compared sample with the control sample of the same number; compiler.replicate_pairs), an assumption the
registry does not state. Every row carries it (pair_by), and with `replicate` a sample left without a pair is said
to have no pair by replicate number, so the card names the pairs as assumed and names the samples left out.

A pair of the table without a value (NaN: e.g. a share of 0 loops) is not judged and not dropped silently:
n_missing counts the pairs of the three sets without a value, and `missing` says which and why (the pair table's
not_evaluable reasons when it has them); the verdict is over the pairs with a value, and not_evaluable when a set
has none left. An infinite pair value (a log ratio against a count of 0) is a value: it is judged like any other.

The input tables are read together. Rows are judged within each analysis (the identity columns branch, analysis,
window_bp, tolerance_bp, flank_bp the tables carry). When an analysis has several depth seeds, every seed is judged
on its own and one more row (depth_seed empty) combines them: beyond only when every seed is beyond, within only
when every seed is within, not_evaluable when every seed is, `uncertain` when the seeds disagree; its margin is the
smallest seed margin and margin_max the largest, the per-seed margins stay in the seed rows. Every table has the
n_seeds and margin_max columns (empty on rows that combine nothing), so the tables of several analyses merge into
one delivered table. The `analysis` column is the result_key, unless the pairs hold several analyses: then each
keeps its own label.

A judged group must be one analysis: each sample pair at most once (per positions_from where the table has it), no more across pairs than reference samples x
condition samples, and not rows with a depth seed next to rows without one. Otherwise the step fails (MixedPairs)
instead of pooling two depth branches into one verdict."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import half_source, identity, outputs, read_table, with_identity, write_table
from ._filters import same_value
from .replicate_noise import NO_REPLICATES

COLUMNS = ['metric', 'reference_condition', 'condition', 'direction', 'within', 'orientation', 'n_within_reference',
           'within_reference_min', 'within_reference_max', 'n_within_condition', 'within_condition_min',
           'within_condition_max', 'n_across', 'across_min', 'across_mean', 'across_max', 'margin', 'verdict', 'noise',
           'strength', 'n_missing', 'missing', 'evidence', 'paired', 'pairs', 'paired_change', 'paired_log2_ratio',
           'paired_direction', 'unpaired_verdict', 'unpaired_margin', 'single_sides', 'split_sides', 'pair_by',
           'ruler_depth_ratio_min', 'ruler_depth_ratio_max', 'across_depth_ratio_min', 'across_depth_ratio_max', 'ruler_depth_ratios']
# Each sample's own value in a pair table, as (column of sample_a, column of sample_b): sample_pair_difference writes
# value_a/value_b, crossed_insulation_pairs level_median_depth/median_depth_b (the median insulation of each sample on the
# positions; a row whose a_measured is false has no own value of sample_a: its level is the mean of other samples)
OWN_VALUES = (('value_a', 'value_b'), ('level_median_depth', 'median_depth_b'))
# How the declared pairs were made (pair_by): stated by the registry or the caller, or by replicate number (assumed)
PAIR_BY = ('registry', 'replicate')
# Identity columns that name one analysis (COLUMNS.md); depth_seed is handled by the seed rule.
GROUPS = ('branch', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'motif_class')
SEED_COLUMNS = ['n_seeds', 'margin_max']
# Columns that make two rows of the same sample pair different measurements of one analysis (crossed_insulation_pairs
# measures each pair once on the positions of each reference replicate); a pair repeated with these equal is a mix.
PAIR_KEYS = ('positions_from',)


BEYOND, WITHIN = 'beyond_replicate_variation', 'within_replicate_variation'
# The same rule when the only ruler is the split halves (no real replicate pair in the threshold): what was exceeded
# is the split-half noise, the counting noise of half the reads, not the variation between replicates
BEYOND_HALVES, WITHIN_HALVES = 'beyond_split_half_noise', 'within_split_half_noise'
ON_HALVES = {BEYOND: BEYOND_HALVES, WITHIN: WITHIN_HALVES}


def samples_of(table, a, b, condition, rows):
    """How many samples a condition has in the table: from the sample columns, else 1 when it has no within row
    (a single sample has no pair with itself) and 2 otherwise."""
    if {'sample_a', 'sample_b'} <= set(table):
        return len(set(table.loc[a == condition, 'sample_a'].dropna()) | set(table.loc[b == condition, 'sample_b'].dropna()))
    return 1 if not rows.any() else 2


def weak_evidence(lone, split=()):
    """The evidence column of a verdict with a side that has a single sample (module docstring); split: the sides
    whose noise ruler is the difference between the two split halves of their sample."""
    text = (f"weak: {' and '.join(lone)} {'has' if len(lone) == 1 else 'have'} a single sample, so the variation "
            f"between {'its' if len(lone) == 1 else 'their'} replicates is not seen")
    if split:
        text += (f"; the noise ruler of {' and '.join(split)} is the difference between two random halves of "
                 f"{'its' if len(split) == 1 else 'each'} sample's reads (split-half pseudoreplicates, half depth, "
                 f"counting noise only)")
    return text


def half_pairs(halves, values):
    """{condition: the values of its split-half pairs} of a halves table: rows whose two samples are the two halves of
    one sample (half_source), in one condition."""
    if halves is None or halves.empty or not {'sample_a', 'sample_b'} <= set(halves):
        return {}
    a = halves['condition_a'] if 'condition_a' in halves else halves['condition']
    b = halves['condition_b'] if 'condition_b' in halves else halves['condition']
    src_a, src_b = halves['sample_a'].map(half_source), halves['sample_b'].map(half_source)
    own = src_a.notna() & (src_a == src_b) & (halves['sample_a'] != halves['sample_b']) & (a == b)
    numbers = pd.to_numeric(halves.loc[own, values], errors='coerce')
    return {c: numbers[a[own] == c].dropna() for c in dict.fromkeys(a[own])}


def noise_of(within):
    """The within-condition threshold's own variation: the range of the replicate pairs (empty with fewer than two)."""
    within = [float(x) for x in within if np.isfinite(x)]
    return max(within) - min(within) if len(within) > 1 else np.nan


def strength_of(verdict, margin, noise):
    """clear / marginal / not_clear of one verdict (module docstring); a verdict on the split halves alone is at most
    weak (beyond split-half noise is not a clear change: the ruler is counting noise only)."""
    if verdict not in (BEYOND, WITHIN, BEYOND_HALVES, WITHIN_HALVES) or np.isnan(margin):
        return 'not_clear'
    if np.isfinite(noise) and abs(margin) < noise:
        return 'marginal'
    return {BEYOND: 'clear', BEYOND_HALVES: 'weak'}.get(verdict, 'not_clear')


class MixedPairs(ValueError):
    """The pairs of one judged group are not one analysis: no verdict is given."""


def check_pairs(table, a, b, reference, directional, orientation):
    """One judged group holds each sample pair once (per PAIR_KEYS) and at most as many across pairs as the samples
    allow (per PAIR_KEYS value).

    More rows means two analyses were read as one (e.g. full-depth rows labelled with a depth seed, judged
    together with the equal-depth rows of that seed): the verdict would pool two branches, so none is given."""
    if not {'sample_a', 'sample_b'} <= set(table):
        return
    repeated = table.duplicated(['sample_a', 'sample_b'] + [c for c in PAIR_KEYS if c in table], keep=False)
    if repeated.any():
        pairs = sorted({f'{x}/{y}' for x, y in table.loc[repeated, ['sample_a', 'sample_b']].itertuples(index=False)})
        raise MixedPairs(f"pair_contrast: {len(pairs)} sample pairs appear more than once in one judged group "
                         f"({', '.join(pairs[:4])}{' …' if len(pairs) > 4 else ''}); the rows mix analyses "
                         f"(different depth branches or seeds under one label), no verdict is given")
    samples = {}
    for side, cond in (('sample_a', a), ('sample_b', b)):
        for sample, condition in zip(table[side], cond):
            samples.setdefault(condition, set()).add(sample)
    n_ref = len(samples.get(reference, ()))
    for condition, members in samples.items():
        if condition == reference:
            continue
        forward, backward = (a == reference) & (b == condition), (a == condition) & (b == reference)
        across = (backward if orientation == 'condition_to_reference' else forward) if directional else forward | backward
        expected = n_ref * len(members) * max([1] + [table.loc[across, c].nunique() for c in PAIR_KEYS if c in table])
        if across.sum() > expected:
            raise MixedPairs(f"pair_contrast: {int(across.sum())} across pairs for {condition} against {reference}, "
                             f"at most {expected} with {n_ref} x {len(members)} samples; the rows mix analyses, "
                             f"no verdict is given")


def threshold(across, pooled, direction):
    """(margin, verdict) of the across values against the pooled within pairs (module docstring)."""
    margin = across.min() - pooled.max() if direction == 'distance' else pooled.min() - across.max()
    return margin, BEYOND if margin > 0 else WITHIN


def declared_pairs(table, a, b, reference, across, pairs):
    """(mask of the across rows that are declared pairs, {sample of the condition: [its paired reference samples in
    the table]}, the condition's samples without one). pairs: {sample: control sample or list of them}."""
    wanted = {str(k): {str(x) for x in np.atleast_1d(v)} for k, v in (pairs or {}).items()}
    mask, found, members = pd.Series(False, index=table.index), {}, []
    for i in table.index[across]:
        ref, other = ((table.at[i, 'sample_a'], table.at[i, 'sample_b']) if a[i] == reference
                      else (table.at[i, 'sample_b'], table.at[i, 'sample_a']))
        members.append(other)
        if str(ref) in wanted.get(str(other), ()):
            mask[i] = True
            found.setdefault(other, []).append(ref)
    return mask, found, [m for m in dict.fromkeys(members) if m not in found]


def paired_change(table, mask, a, reference):
    """Each declared pair's signed change (condition sample minus its paired control) and log2 ratio (condition sample
    over its control, both values positive; the old overview's log2_ratio_vs_paired) when the pair table carries each
    sample's own value (OWN_VALUES), and whether the changes all point one way."""
    own = next((cols for cols in OWN_VALUES if set(cols) <= set(table)), None)
    if own is None:
        return '', '', ''
    out = []
    for i in table.index[mask]:
        if 'a_measured' in table and not bool(table.at[i, 'a_measured']):
            continue                  # sample_a is not measured in this row (it only names the calling control): no own value to pair
        ref_first = a[i] == reference
        x, y = ((table.at[i, own[0]], table.at[i, own[1]]) if ref_first else (table.at[i, own[1]], table.at[i, own[0]]))
        x, y = float(x), float(y)
        other = table.at[i, 'sample_b'] if ref_first else table.at[i, 'sample_a']
        out.append((other, y - x, np.log2(y / x) if x > 0 and y > 0 else np.nan))
    finite = [d for _, d, _ in out if np.isfinite(d)]
    way = ('' if not finite else 'all up' if all(d > 0 for d in finite) else 'all down' if all(d < 0 for d in finite)
           else 'mixed')
    return ('; '.join(f'{s} {d:+.4g}' for s, d, _ in out),
            '; '.join(f'{s} {r:+.3g}' for s, _, r in out if np.isfinite(r)), way)


def depth_ratios(table, mask, depths):
    """The depth ratio (larger over smaller cis contacts) of each distinct sample pair among the rows of `mask`, as
    [(sample_a, sample_b, ratio)]; a sample without a depth leaves its pair out. Only a reading beside the verdict: the
    verdict rule does not use it."""
    if not depths or not {'sample_a', 'sample_b'} <= set(table):
        return []
    seen, out = set(), []
    for sa, sb in zip(table.loc[mask, 'sample_a'].astype(str), table.loc[mask, 'sample_b'].astype(str)):
        key = tuple(sorted((sa, sb)))
        da, db = depths.get(sa), depths.get(sb)
        if key in seen or not da or not db or da <= 0 or db <= 0:
            continue
        seen.add(key)
        out.append((key[0], key[1], max(da, db) / min(da, db)))
    return out


def contrast(table, value, reference, direction, directional, within='both', orientation='reference_to_condition',
             pairs=None, halves=None, depths=None):
    a = table['condition_a'] if 'condition_a' in table else table['condition']
    b = table['condition_b'] if 'condition_b' in table else table['condition']
    check_pairs(table, a, b, reference, directional, orientation)
    values = pd.to_numeric(table[value], errors='coerce')
    rows = []
    for condition in [c for c in dict.fromkeys(list(a) + list(b)) if c != reference]:
        ref_rows, c_rows = (a == reference) & (b == reference), (a == condition) & (b == condition)
        within_ref = values[ref_rows].dropna()
        within_c = values[c_rows].dropna()
        # no row at all for a within set: that condition has one sample, there is no replicate pair of its own
        lone = [c for c, rows_ in ((reference, ref_rows), (condition, c_rows))
                if not rows_.any() and (c == reference or within == 'both')]
        # a lone side with split halves takes their distance as its within set (module docstring)
        split = [c for c in lone if len((halves or {}).get(c, ())) > 0]
        replicate_pairs = list(within_ref) + list(within_c)
        # the real replicate pairs the threshold reads; none: the ruler is the split halves alone
        real_pool = list(within_ref) if within == 'reference' else replicate_pairs
        if reference in split:
            within_ref = halves[reference]
        if condition in split:
            within_c = halves[condition]
        single = len(lone) - len(split) == (2 if within == 'both' else 1)
        # within=reference does not use the condition's own pairs, but one sample of it is still weak evidence
        alone = lone + ([condition] if condition not in lone and samples_of(table, a, b, condition, c_rows) == 1 else [])
        across = ((a == condition) & (b == reference) if orientation == 'condition_to_reference'
                  else (a == reference) & (b == condition))
        if not directional:
            across |= (a == condition) & (b == reference)
        # pairs declared (registry paired_control or batch, or the caller): the across set is the declared pairs,
        # when every sample of the condition has one; the all-pairs verdict stays beside it
        paired, pair_text, unpaired, change, ratio, way = '', '', {}, '', '', ''
        if pairs and not {'sample_a', 'sample_b'} <= set(table):
            paired = 'unpaired: the table has no sample columns, so the declared pairs cannot be found'
        elif pairs:
            mask, found, without = declared_pairs(table, a, b, reference, across, pairs)
            conditions = {}
            for side, labels in (('sample_a', a), ('sample_b', b)):
                conditions.update(zip(table[side].astype(str), labels))
            unused = []
            for sample, mates in pairs.items():
                if conditions.get(str(sample)) != condition:
                    continue
                for mate in map(str, np.atleast_1d(mates)):
                    if mate in set(map(str, found.get(sample, []))):
                        continue
                    reason = ('missing sample in table' if mate not in conditions else
                              f"condition {conditions[mate]} is not reference {reference}" if conditions[mate] != reference else
                              'missing across row in this orientation')
                    unused.append(f'{sample}->{mate}: {reason}')
            pair_text = '; '.join(f"{'/'.join(map(str, refs))}->{s}" for s, refs in found.items())
            if found and not without:
                every = values[across].dropna()
                across, paired = mask, 'paired'
                change, ratio, way = paired_change(table, mask, a, reference)
                unpaired = {'all': every}
            elif found or without:
                paired = f"unpaired: no declared pair for {', '.join(map(str, without))}"
            if unused:
                # The verdict still compares with its declared reference; other-condition mates are not that contrast.
                paired = 'unpaired: ' + '; '.join(unused)
                # A partially available list must not silently become a different paired comparison.
                across = ((a == condition) & (b == reference) if orientation == 'condition_to_reference'
                          else (a == reference) & (b == condition))
                if not directional:
                    across |= (a == condition) & (b == reference)
                unpaired, change, ratio, way = {}, '', '', ''
        used = ref_rows | across | (c_rows if within == 'both' else False)
        # the depth ratio of each pair of the ruler and of the step (read-only: the rule above does not use it)
        ruler_depth = depth_ratios(table, ref_rows | (c_rows if within == 'both' else False), depths)
        across_depth = depth_ratios(table, across, depths)
        absent = used & values.isna()
        missing = ''
        if absent.any():
            reasons = (list(dict.fromkeys(str(x) for x in table.loc[absent, 'not_evaluable'] if pd.notna(x) and str(x)))
                       if 'not_evaluable' in table else [])
            missing = (f"{int(absent.sum())} of {int(used.sum())} pairs have no value"
                       + (f" ({'; '.join(reasons)})" if reasons else ''))
        across = values[across].dropna()
        if split and across.empty:
            # no across value because a side has one sample (crossed insulation measures a control replicate only on
            # another replicate's boundaries, Rao): the split halves give a ruler but nothing to judge with it
            split, single = [], True
        pooled = within_ref if within == 'reference' else pd.concat([within_ref, within_c])
        # one side without replicates, the other with: judged against the pairs there are, the evidence is weak
        evidence = weak_evidence(alone, split) if alone else ''
        if single:
            # no within pair on any side: no threshold. Also when the across pairs are missing because of it: crossed
            # insulation measures a control replicate only on another replicate's boundaries (Rao, 11-15)
            margin, verdict = np.nan, NO_REPLICATES
        elif ((within_ref.empty and (reference not in lone or reference in split))
              or (within == 'both' and within_c.empty and (condition not in lone or condition in split)) or across.empty):
            margin, verdict = np.nan, 'not_evaluable'
        else:
            margin, verdict = threshold(across, pooled, direction)
        if unpaired:
            every = unpaired['all']
            unpaired = (dict(margin=np.nan, verdict=verdict) if verdict in (NO_REPLICATES, 'not_evaluable') or every.empty
                        else dict(zip(('margin', 'verdict'), threshold(every, pooled, direction))))
        if split and not real_pool:
            # the threshold is the split halves alone (every side it reads a single sample, Rao): the verdict says what
            # was exceeded, split-half noise (counting noise of half the reads), not replicate variation; the
            # strength is at most weak (strength_of). With a real replicate pair in the threshold it is as before.
            verdict = ON_HALVES.get(verdict, verdict)
            if unpaired:
                unpaired['verdict'] = ON_HALVES.get(unpaired['verdict'], unpaired['verdict'])
        span = lambda s, f: float(f(s)) if len(s) else np.nan
        # the threshold's own variation reads replicate pairs of one scale: the split halves (half depth, counting
        # noise only) only when there are fewer than two replicate pairs (every side a single sample)
        # within = reference: the ruler is the reference condition's pairs, so is the noise (the strength grade): the compared
        # condition's own pairs (a shallow replicate, say) stay out of it as they stay out of the threshold
        noise_pairs = list(within_ref) if within == 'reference' and len(within_ref) > 1 and reference not in split else replicate_pairs
        noise = noise_of(noise_pairs if len(noise_pairs) > 1 else list(within_ref) + list(within_c))
        strength = strength_of(verdict, float(margin), noise)
        if alone and strength == 'clear':
            # a side of the comparison has one sample (split halves or not): its own biological variation is not seen,
            # so the grade is weak at most, never clear (lead 11-15: "clear (weak evidence)" contradicts itself); the
            # card names the single side (single_sides) and which of them is on split halves only (split_sides)
            strength = 'weak'
        rows.append(dict(metric=value, reference_condition=reference, condition=condition, direction=direction,
                         within=within, orientation=orientation if directional else '', n_within_reference=len(within_ref), within_reference_min=span(within_ref, np.min),
                         within_reference_max=span(within_ref, np.max), n_within_condition=len(within_c),
                         within_condition_min=span(within_c, np.min), within_condition_max=span(within_c, np.max),
                         n_across=len(across), across_min=span(across, np.min), across_mean=span(across, np.mean),
                         across_max=span(across, np.max), margin=float(margin), verdict=verdict, noise=noise,
                         strength=strength, n_missing=int(absent.sum()), single_sides=', '.join(map(str, alone)),
                         split_sides=', '.join(map(str, split)),
                         missing=missing, evidence=evidence, paired=paired, pairs=pair_text, paired_change=change,
                         paired_log2_ratio=ratio, paired_direction=way, unpaired_verdict=unpaired.get('verdict', ''),
                         unpaired_margin=float(unpaired.get('margin', np.nan)),
                         ruler_depth_ratio_min=min((r for *_, r in ruler_depth), default=np.nan),
                         ruler_depth_ratio_max=max((r for *_, r in ruler_depth), default=np.nan),
                         across_depth_ratio_min=min((r for *_, r in across_depth), default=np.nan),
                         across_depth_ratio_max=max((r for *_, r in across_depth), default=np.nan),
                         ruler_depth_ratios='; '.join(f'{x}/{y} {r:.3g}x' for x, y, r in ruler_depth)))
    return rows


# What the `difference` column of a pair table is, by the difference rule that made it (sample_pair_difference keeps the
# rule in the pair table object's `difference` fact): the scale a step difference and a replicate-pair difference share.
DIFFERENCE_UNITS = {'abs_difference': 'absolute difference (the unit of the quantity)',
                    'abs_log2_ratio': 'absolute log2 ratio (|log2(b/a)|, unitless)'}
RULER_COLUMNS = ['difference_unit', 'step_difference', 'step_difference_min', 'step_difference_max', 'n_step_pairs',
                 'ruler_condition', 'ruler_min', 'ruler_max', 'n_ruler_pairs', 'step_vs_ruler']
BEYOND_RULER, WITHIN_RULER = 'beyond_ruler_pairs', 'within_ruler_pairs'


def beside_ruler(table, first, second, ruler, unit=''):
    """One comparison of two conditions and the ruler condition's replicate pairs, side by side on one scale: the
    pair table's `difference` column (a pair table from sample_pair_difference holds every pair of samples, so the
    difference of two samples across the conditions and the difference of two replicates of the ruler condition are
    the same number made by the same rule; an infinite difference is a value there, as in the verdict).

    step_difference is the mean of the finite differences of the sample pairs with one sample in each of the two
    conditions (min and max beside it, n_step_pairs of them); ruler_min and ruler_max are the smallest and largest
    difference of the sample pairs inside the ruler condition (n_ruler_pairs of them); with depth seeds every seed's
    pairs are in. step_vs_ruler says only whether the step difference is larger than every ruler pair
    (beyond_ruler_pairs) or not (within_ruler_pairs): a reading, not a verdict (the ruler condition's replicates
    are not the replicates of the two conditions compared). Empty when the ruler condition has no pair or the
    conditions no across pair."""
    a, b = table['condition_a'], table['condition_b']
    values = pd.to_numeric(table['difference'], errors='coerce')
    across = values[((a == first) & (b == second)) | ((a == second) & (b == first))]
    across = across.dropna()   # an infinite difference (a log ratio against a count of 0) is a value, as in the verdict
    own = (values[(a == ruler) & (b == ruler)] if ruler else values[:0]).dropna()
    mean = float(across.mean()) if len(across) else np.nan
    return dict(difference_unit=unit, step_difference=mean,
                step_difference_min=float(across.min()) if len(across) else np.nan,
                step_difference_max=float(across.max()) if len(across) else np.nan, n_step_pairs=len(across),
                ruler_condition=ruler or '', ruler_min=float(own.min()) if len(own) else np.nan,
                ruler_max=float(own.max()) if len(own) else np.nan, n_ruler_pairs=len(own),
                step_vs_ruler=('' if not (len(across) and len(own)) else BEYOND_RULER if mean > own.max() else WITHIN_RULER))


def first_of(rows, key):
    return next((row[key] for row in rows if row.get(key)), '')


def combine(seed_rows):
    """One row over the seeds of one condition: the verdict all seeds share, else uncertain."""
    verdicts = {row['verdict'] for row in seed_rows}
    # an infinite seed margin (a log ratio against a count of 0) is a margin; the seeds' spread is over the finite ones
    margins = [row['margin'] for row in seed_rows if not np.isnan(row['margin'])]
    finite = [x for x in margins if np.isfinite(x)]
    first = seed_rows[0]
    verdict = verdicts.pop() if len(verdicts) == 1 else 'uncertain'
    single = first_of(seed_rows, 'single_sides')
    # strength reads the seed margin nearest the threshold (beyond: the smallest; within: the largest)
    near = (max(margins) if verdict in (WITHIN, WITHIN_HALVES) else min(margins)) if margins else np.nan
    noises = [row['noise'] for row in seed_rows if np.isfinite(row['noise'])]
    noise = max(noises + ([max(finite) - min(finite)] if len(finite) > 1 else [])) if noises or len(finite) > 1 else np.nan
    missing = '; '.join(dict.fromkeys(row['missing'] for row in seed_rows if row.get('missing')))
    evidence = '; '.join(dict.fromkeys(row['evidence'] for row in seed_rows if row.get('evidence')))
    unpaired = {row.get('unpaired_verdict') for row in seed_rows}
    paired = dict(paired=first_of(seed_rows, 'paired'), pairs=first_of(seed_rows, 'pairs'), paired_change='',
                  paired_log2_ratio='',
                  paired_direction=(seed_rows[0].get('paired_direction', '')
                                    if len({row.get('paired_direction') for row in seed_rows}) == 1 else 'mixed'),
                  unpaired_verdict=unpaired.pop() if len(unpaired) == 1 else 'uncertain',
                  unpaired_margin=min((row['unpaired_margin'] for row in seed_rows
                                       if not np.isnan(row.get('unpaired_margin', np.nan))), default=np.nan))
    return dict({k: first[k] for k in ('metric', 'reference_condition', 'condition', 'direction', 'within', 'orientation')},
                verdict=verdict, n_seeds=len(seed_rows), margin=min(margins) if margins else np.nan,
                n_missing=sum(row.get('n_missing', 0) for row in seed_rows), missing=missing, evidence=evidence, **paired,
                margin_max=max(margins) if margins else np.nan, noise=noise, single_sides=single,
                split_sides=first_of(seed_rows, 'split_sides'),
                strength=('weak' if single and strength_of(verdict, near, noise) == 'clear'
                          else strength_of(verdict, near, noise)))


def judge(table, params, halves=None):
    """Rows for one analysis: plain rows with at most one seed, seed rows plus combined rows with several. halves: the
    split-half pairs of this analysis (half_pairs), read only without depth seeds."""
    args = (params['value'], params['reference_condition'], params['direction'], params['directional'], params['within'],
            params['orientation'], params.get('pairs'))
    seeds = list(dict.fromkeys(table['depth_seed'].dropna())) if 'depth_seed' in table else []
    if seeds and table['depth_seed'].isna().any():
        raise MixedPairs("pair_contrast: one judged group has rows with a depth seed and rows without one "
                         "(equal-depth and full-depth rows under one label); no verdict is given")
    # the depth ratios are those of the full-depth maps: a depth seed's maps are brought to equal depth, so none there
    depths = None if seeds else params.get('sample_depths')
    if len(seeds) < 2:
        return [dict(row, **{'depth_seed': seed for seed in seeds})
                for row in contrast(table, *args, halves=None if seeds else halves, depths=depths)]
    per_seed = {seed: contrast(table.loc[table.depth_seed == seed], *args) for seed in seeds}
    rows = [dict(row, depth_seed=seed) for seed, part in per_seed.items() for row in part]
    conditions = dict.fromkeys(row['condition'] for part in per_seed.values() for row in part)
    return rows + [combine([row for part in per_seed.values() for row in part if row['condition'] == condition])
                   for condition in conditions]


def same_group(halves, groups, key):
    """The rows of the halves table in the judged group `key` (identity columns the halves table has; NaN equals NaN)."""
    keep = pd.Series(True, index=halves.index)
    for column, value in zip(groups, key):
        if column in halves:
            keep &= halves[column].isna() if pd.isna(value) else same_value(halves[column], value)
    return halves.loc[keep]


def between_rows(part, params, split):
    """Rows of two conditions compared with each other, neither the control: for every two of params['between'] (in
    the order given, each pair once) the same judge as against the control, the first condition as the reference and the
    second as the compared one, on the pair table's own pairs: the replicate pairs of each condition and the pairs
    across them, so the ruler, the rule, the strength and the words are those of the verdict against the control.
    Declared pairs (paired controls) are the control's and are not used. Nothing for a pair none of whose conditions the
    table has; a table that holds no pair across the two (crossed insulation measures only against the control's
    positions) gives not_evaluable for it."""
    a = part['condition_a'] if 'condition_a' in part else part['condition']
    b = part['condition_b'] if 'condition_b' in part else part['condition']
    present = set(a) | set(b)
    rows = []
    for first, second in combinations(dict.fromkeys(params['between']), 2):
        if first not in present or second not in present:
            continue
        mine = part.loc[a.isin([first, second]) & b.isin([first, second])]
        judged = judge(mine, dict(params, reference_condition=first, pairs={}), split)
        rows += [row for row in judged if row['condition'] == second]
    return rows


def run(ctx, inputs, params):
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['pairs']], ignore_index=True)
    halves = (pd.concat([read_table(obj.path)[0] for obj in inputs.get('halves') or []], ignore_index=True)
              if inputs.get('halves') else None)
    if params['filter']:
        for column, wanted in params['filter'].items():
            table = table.loc[same_value(table[column], wanted)]
            if halves is not None and column in halves:
                halves = halves.loc[same_value(halves[column], wanted)]
    groups = [c for c in GROUPS if c in table]
    rows, between = [], []
    for key, part in (table.groupby(groups, sort=False, dropna=False) if groups else [((), table)]):
        key = key if isinstance(key, tuple) else (key,)
        split = half_pairs(same_group(halves, groups, key), params['value']) if halves is not None else {}
        rows += [dict(zip(groups, key), **row) for row in judge(part, params, split)]
        if params.get('between'):
            between += [dict(zip(groups, key), **row) for row in between_rows(part, params, split)]
    by = params.get('pair_by') or 'registry'
    if by not in PAIR_BY:
        raise ValueError(f"pair_contrast: pair_by is {by!r}; it is one of {', '.join(PAIR_BY)}")
    for row in rows:
        # pairs made from the replicate numbers are an assumption: every row says so, and a sample left out says why
        row['pair_by'] = by
        if by == 'replicate' and str(row.get('paired') or '').startswith('unpaired: no declared pair for '):
            row['paired'] = row['paired'].replace('no declared pair for', 'no pair by replicate number for', 1)
    for row in between:
        row['pair_by'] = 'not used'   # the control's declared pairs do not apply between two other conditions
    # One subdirectory per window and seed, as replicate_retention: several windows or seeds in one run would
    # otherwise write the same file and the delivery would keep only the last.
    where = ('result/pair_contrast/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"w{params['window']}/" if params['window'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    facts = {'reference_condition': params['reference_condition'], 'value': params['value'],
             'direction': params['direction'], 'directional': params['directional'], 'within': params['within'],
             'orientation': params['orientation'], 'pairs': params.get('pairs') or {}}

    def frame_of(found, name):
        seeded = any('n_seeds' in row for row in found)
        columns = (groups + (['depth_seed'] if any('depth_seed' in row for row in found) else []) + COLUMNS
                   + SEED_COLUMNS)
        frame = pd.DataFrame(found, columns=columns)
        # Labels from the parameters, unless the tables already carry the column (one table per seed or window).
        ident = {k: v for k, v in identity(params, window_bp=params['window'] or None).items()
                 if k not in frame and not (seeded and k in ('branch', 'depth_seed'))}
        # The verdict's rows are labelled by its own result_key, also when its pairs carry one analysis label (two
        # verdicts on the same pairs, e.g. against the reference and against the treated condition, stay apart);
        # a verdict judging several analyses at once (e.g. anchor-peak groups) keeps each analysis's label.
        label = identity(params).get('analysis')
        if label and 'analysis' in frame and table['analysis'].nunique(dropna=False) == 1:
            frame['analysis'] = label
        frame = with_identity(frame, ident)
        # analysis right after branch, whether the pairs carried it or it came from the result_key: verdict tables
        # of every family then share one column order and merge on delivery
        if {'branch', 'analysis'} <= set(frame):
            order = [c for c in frame if c != 'analysis']
            order.insert(order.index('branch') + 1, 'analysis')
            frame = frame[order]
        return frame, seeded

    frame, seeded = frame_of(rows, 'contrast')
    path = write_table(ctx, where + 'contrast.parquet', frame, facts, tsv=True)
    if between:
        # a second table in the same folder (the output's bundle carries it), the same columns: reference_condition is
        # the first of the two conditions compared, so a reader of contrast.tsv never meets a row not against the control
        frame_b, _ = frame_of(between, 'between')
        write_table(ctx, where + 'between.parquet', frame_b, dict(facts, between=list(params['between'])), tsv=True)
    verdicts = frame.loc[frame.n_seeds.notna()] if seeded else frame
    return outputs({'contrast': path}, facts={'contrast': facts},
                   stats={f'n_{k}': int(v) for k, v in verdicts.verdict.value_counts().items()})
